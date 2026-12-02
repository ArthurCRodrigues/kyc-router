# How agents work in this repository

Phases 2 and 3 established the expected pattern: `PROJECT.md` defines the
deliverables; investigation produces retained evidence; decisions are frozen in
configuration; reusable behavior moves into `src/`; experiments, concepts, and
phase outcomes receive different documents; and every entry point is updated.
Continue that pattern in later phases.

## Start with the project, not the task in isolation

Before working, read:

- `PROJECT.md` for the current phase and its required deliverables;
- `EXPERIMENT_DESIGN.md` for the rules of the experiment;
- `docs/README.md` for the documentation structure;
- the current phase record and the relevant reports, configuration, source, and
  tests.

`PROJECT.md` defines what a phase must deliver. Turn those deliverables into the
working checklist. Do not close a phase, update its status, or move to the next
one until every relevant item has been implemented, checked, and documented.

## Research work must teach as well as measure

Every interesting concept introduced by the work needs an explanation in
`docs/learning/`. Write it while using the concept, not as end-of-project cleanup.

“Interesting concept” includes focused ideas, not only broad subjects. Existing
examples include:

- what transformer-based OCR is and how TrOCR reads an image;
- image patches, attention, and autoregressive generation;
- teacher forcing, loss, gradients, and checkpoint selection;
- Exact Match, edit distance, and CER;
- GPU synchronization, transfer cost, caching, and queues;
- homographies, canonical coordinates, and controlled degradation.

Apply the same standard to future work. An OCR-free phase should explain the
model architecture, image-to-sequence behavior, target serialization, training,
and decoding concepts it actually uses. A routing phase should explain its
features, labels, decision rule, oracle, and tradeoffs.

Learning documents should answer:

1. What is the concept?
2. Why does it appear here?
3. How does the project use it?
4. What can go wrong or be misinterpreted?
5. Where can the reader see it executed in this repository?

Write for someone learning through this project. Use a concrete project example,
then link to its execution, implementation, experiment, and an authoritative
external reference where useful.

## Every experiment needs a complete record

If code was run to answer a research question, document it in
`docs/experiments/`. The report must make the result understandable without
reconstructing notebook cells or terminal history.

Record, when applicable:

- the question and comparison;
- data source and split boundary;
- model, checkpoint, configuration, seed, and relevant environment;
- procedure and selection rule;
- metrics with raw counts and denominators;
- timing boundary and hardware for performance claims;
- failures, regressions, negative results, and limitations;
- saved artifacts and the exact reproduction entry point;
- the decision made from the evidence.

Keep named runs historical. Do not rewrite an old report because a later model,
path, or policy became preferred. Add the new result and link the decision.

## Documentation must never drift from the work

Stale documentation is a defect. When behavior, configuration, results, paths,
or project status change, update every maintained document that describes them
in the same change.

Follow the ownership and directory structure in `docs/README.md`. Keep one
authoritative copy of each fact and link to it elsewhere: configuration values
belong in versioned config files, measured results in experiment reports, phase
status in `PROJECT.md`, and concept explanations in learning documents.

When adding or moving documentation, update `docs/README.md` and every affected
link. Clearly label historical evidence as historical. Never make old evidence
look as though it was produced by newer code.

## Keep the implementation proportional

Build the simplest complete implementation needed by the current phase. Prefer
small functions, explicit inputs, and direct composition. Avoid speculative
abstractions and future-phase infrastructure. Frozen behavior belongs in
versioned configuration rather than duplicated constants.

Once exploratory behavior becomes a dependency for later phases, move it into
`src/kyc_router/`, give it focused tests, and document its public boundary. Keep
the research evidence that justified it.

## Finish the whole change

Before reporting completion, confirm that:

- the relevant `PROJECT.md` deliverables are satisfied;
- every meaningful experiment has a complete report;
- every newly introduced concept has appropriate learning documentation;
- source, configuration, phase records, guides, architecture, and navigation all
  agree with the delivered behavior;
- negative findings and limitations remain visible;
- the final response states what changed, what the evidence showed, and what is
  still limited.

For Git delivery, keep commits scoped. Pull requests should use **Summary**,
**Deliverables**, **Validation**, and **Known limitations** without copying the
full phase or experiment report.
