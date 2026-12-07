# Documentation

These documents are the specification of the project. Code must follow them. When the code needs to differ, change the documents first: add or supersede an ADR, then update the affected pages in the same change.

## Reading order

| # | Document | Answers |
|---|---|---|
| 01 | [Problem statement](01-problem-statement.md) | What are we solving, for whom, and what counts as success? |
| 02 | [Dataset](02-dataset.md) | What exactly is in the data, how is it coded, and what are its traps? |
| 03 | [Literature review](03-literature-review.md) | What has been done, and what does it imply for our design? |
| 04 | [Method: PSNet](04-method-psnet.md) | Which algorithm do we use, specified to the layer and hyperparameter? |
| 05 | [Evaluation protocol](05-evaluation-protocol.md) | How do we measure it without fooling ourselves? Which experiments do we run? |
| 06 | [Software architecture](06-software-architecture.md) | How is the code organised, and what are the modules, interfaces, configs, CLI and outputs? |
| 07 | [Coding standards](07-coding-standards.md) | How must the code be written, tested and committed? |
| 08 | [Implementation plan](08-implementation-plan.md) | In which order do we build it, and when is each step done? |
| ADR | [Architecture decision records](adr/README.md) | Why were the key decisions taken? |
| — | [Known issues](known-issues.md) | What is wrong or unresolved, with evidence and proposed fixes? |

## Conventions used in these documents

- **Patty** is the physical sample, and the unit of analysis. **Pixel** is one HSI spectrum. **Scan** is one microNIR spectrum.
- **Level** is the protein inclusion in % w/w (0–6). **Cell** is one protein × level group, e.g. `PP-3`. Controls form the cell `C-0`.
- **Day** is the acquisition-day folder ID of the HSI data, e.g. `250124` or `250131_01`.
- Requirement keywords **must**, **should** and **may** follow RFC 2119.
- Facts checked directly against the data files in this repository are marked *(verified)*. Everything else is cited.

## Folder name

The project documents live in `documentation/`, not `docs/`. On Windows `docs/` and the existing `Docs/` (reference papers) are the same folder, because paths are case-insensitive. Mixing the two would break the repository on case-sensitive systems.
