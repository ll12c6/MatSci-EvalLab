# Synthetic materials exercises v1

200 self-authored, programmatically generated numerical exercises: 160 training and 40 validation, seed 42. These are pipeline-development data, not a replacement for MatSciBench or an independently expert-reviewed domain corpus.

Every row contains a unique qid, fixed mathematical template family, split, topic, source, generator version, seed, sampled parameters, reference number/unit, conversational prompt, and concise worked completion ending in one boxed answer. English is used to match the intended benchmark language.

Train families (20 each): cell_density, bragg_spacing, arrhenius_diffusivity, fick_flux, axial_extension, shear_strain, pressure_conversion, length_conversion.

Validation families (10 each): vacancy_fraction, rms_displacement, elastic_energy, diffusivity_conversion. Whole template families are held out, including both directions of a unit conversion. Related physical concepts can still span splits; this is a template holdout, not a guarantee of independent concepts.

Generation does not consume benchmark questions or answers. An optional local benchmark file is read only by the auditor to check question-text overlap; the benchmark is not redistributed here.

audit.json records inverse-equation numerical checks, split counts, dataset/source hashes, and exact/near-text overlap screening against all 1,340 local MatSciBench questions. No candidates were found at the documented lexical threshold. This is not proof of zero semantic or pretraining contamination.

generation.json and the JSONL files can be regenerated with training.data. Run training.audit afterwards. See ../../docs/TRAINING_GUIDE_ZH.md for exact commands, assumptions, limitations, and training instructions.
