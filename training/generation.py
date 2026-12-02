"""Explicit greedy generation, including verification of Transformers' merged config."""

PROTOCOL = "explicit-greedy-v1"
DESCRIPTION = "greedy, one beam, identical budget; alternate first mode per question"


def validate_config(config, budget):
    expected = {"do_sample": False, "num_beams": 1, "num_return_sequences": 1,
                "max_new_tokens": budget, "use_cache": True}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Effective generation config mismatch: {key}")


def greedy_arguments(model, tokenizer, budget):
    # False/1 equal the global defaults and can otherwise be overwritten by
    # model defaults in Transformers >= 4.50. Protect both merging and kwargs.
    from transformers import GenerationConfig
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=budget,
                              eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id,
                              bos_token_id=tokenizer.bos_token_id, use_cache=True)
    kwargs = {"generation_config": config, "use_model_defaults": False,
              "do_sample": False, "num_beams": 1}
    # Use the installed library's actual merge logic, not just our requested dict.
    effective, _ = model._prepare_generation_config(**kwargs)
    validate_config(effective.to_dict(), budget)
    if effective.get_generation_mode().value != "greedy_search":
        raise ValueError("The resolved generation mode is not greedy_search.")
    return kwargs, effective.to_dict()


def validate_source_protocol(provenance, budget):
    if provenance.get("generation_protocol") != PROTOCOL:
        raise ValueError("Source predates the greedy-decoding fix or has a different protocol. "
                         "Run task 09 again before task 10; keep the historical results.")
    config = provenance.get("effective_generation_config", {})
    validate_config(config, budget)
    return config


def repeatability_probe(generate, messages):
    """Repeat one prompt in both modes; compare token IDs, never reference answers."""
    records = []
    for repeat in (1, 2):
        for mode in ("base", "adapter"):
            record = generate(messages, mode)
            records.append({**record, "mode": mode, "repeat": repeat})
    matches = {}
    for mode in ("base", "adapter"):
        first, second = [r for r in records if r["mode"] == mode]
        matches[mode] = (bool(first["token_ids"]) and first["token_ids"] == second["token_ids"]
                         and first["input_ids_sha256"] == second["input_ids_sha256"])
    return {"passed": all(matches.values()), "same_tokens": matches, "records": records,
            "scope": "one prompt, repeated within this process; not a cross-device guarantee"}
