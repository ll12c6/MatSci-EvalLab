import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.budget_diagnostic import load_source
from training.generation import PROTOCOL, greedy_arguments, repeatability_probe, validate_source_protocol


class GenerationProtocolTests(unittest.TestCase):
    def test_old_report_with_greedy_label_is_rejected(self):
        # The old reports claimed greedy while the terminal proved sampling.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.json"
            path.write_text(json.dumps({"provenance": {"status": "completed", "max_new_tokens": 512,
                            "generation": "greedy, one beam, identical budget; alternate first mode per question"}}))
            with self.assertRaisesRegex(ValueError, "predates"):
                load_source(path, {}, [], 1024)

    def test_sampling_cannot_be_mislabeled_with_new_protocol(self):
        provenance = {"generation_protocol": PROTOCOL, "effective_generation_config": {
            "do_sample": False, "num_beams": 1, "num_return_sequences": 1,
            "max_new_tokens": 512, "use_cache": True}}
        validate_source_protocol(provenance, 512)
        provenance["effective_generation_config"]["do_sample"] = True
        with self.assertRaisesRegex(ValueError, "do_sample"):
            validate_source_protocol(provenance, 512)

    def test_repeatability_checks_tokens_even_if_decoded_text_matches(self):
        count = 0
        messages = [{"role": "user", "content": "Independent probe"}]
        def generate(prompt, mode):
            nonlocal count
            self.assertEqual(prompt, messages)
            count += 1
            return {"output": "same decoded text", "token_ids": [2 if count == 4 else 1],
                    "input_ids_sha256": "fixed"}
        report = repeatability_probe(generate, messages)
        self.assertFalse(report["passed"])
        self.assertTrue(report["same_tokens"]["base"])
        self.assertFalse(report["same_tokens"]["adapter"])


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Run in .venv-train for Transformers regression tests")
class TransformersGenerationTests(unittest.TestCase):
    def test_installed_transformers_reproduces_override_and_fix(self):
        from transformers import GenerationConfig
        from transformers.generation.utils import GenerationMixin
        model = SimpleNamespace(generation_config=GenerationConfig(
            do_sample=True, temperature=.7, top_k=20, top_p=.8,
            transformers_version="4.51.0", eos_token_id=31, pad_token_id=0, bos_token_id=1))
        model._prepare_generation_config = lambda *a, **kw: GenerationMixin._prepare_generation_config(model, *a, **kw)
        requested = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=8)
        legacy, _ = model._prepare_generation_config(requested)
        self.assertTrue(legacy.do_sample)
        self.assertEqual(legacy.get_generation_mode().value, "sample")
        tokenizer = SimpleNamespace(eos_token_id=31, pad_token_id=0, bos_token_id=1)
        kwargs, recorded = greedy_arguments(model, tokenizer, 8)
        actual, _ = model._prepare_generation_config(**kwargs)
        self.assertFalse(actual.do_sample)
        self.assertEqual(actual.get_generation_mode().value, "greedy_search")
        self.assertEqual(recorded, actual.to_dict())

    def test_real_tiny_peft_generation_never_calls_sampling(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8))
        model.generation_config = GenerationConfig(do_sample=True, temperature=.7, top_k=20,
            top_p=.8, transformers_version="4.51.0", eos_token_id=31, bos_token_id=1, pad_token_id=0)
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                                               task_type="CAUSAL_LM"))
        model.eval()
        tokenizer = SimpleNamespace(eos_token_id=31, pad_token_id=0, bos_token_id=1)
        kwargs, _ = greedy_arguments(model, tokenizer, 8)
        ids = torch.tensor([[1, 3, 5]])
        with patch("torch.multinomial", side_effect=AssertionError("Unexpected sampling")), torch.inference_mode():
            first = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
            with model.disable_adapter():
                model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
            second = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
