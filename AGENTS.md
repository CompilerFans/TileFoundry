# MetaX kernel optimization skills

When optimizing TileOPs-Metax kernels on MetaX/MACA, first read
[TileFoundry MACA entry](.agents/skills/tilefoundry-maca/SKILL.md).
Then read only the skills and references relevant to the task:

- [MetaX optimization knowledge base](.agents/skills/metax-kernelopt-wiki/SKILL.md): hardware, memory, reduction/norm, GEMM, and optimization cases.
- [Profiling and trace reports](.agents/skills/trace-report/SKILL.md): collect evidence when timings alone do not explain a bottleneck.
- [MHC C500 TileFoundry optimization](.agents/skills/mhc-c500-tilefoundry-optimize/SKILL.md): MHC pre/Sinkhorn/RMSNorm structural tuning, runtime twins, artifact provenance, and TileLang-version comparisons.
- [MACA operator optimization](.agents/skills/maca_operator_skill/SKILL.md): native MACA operator workflows and optimization references.
- [GEMM builtin optimization](.agents/skills/gemm_builtin_optimizer/SKILL.md): native GEMM tasks.
- [MACA unit-test builder](.agents/skills/maca-ut-builder/SKILL.md): explicitly requested standalone native test harnesses.
- vLLM-specific skills under `.agents/skills/`: use for vLLM tasks, not ordinary TileOPs kernel tuning.

Imported skills retain their upstream layout under
`.agents/skill-sources/agent4kernel_all-master/`; `.agents/skills/` exposes
relative symbolic links to their original directories. Resolve bundled references
relative to the original skill directory. Keep the source tree and links together
when copying or checking out this repository.

Upstream paths, hosts, credentials, containers, and plugin commands describe the
original environment; they are not configured defaults for this workspace or
authorization to access another system. Use the current task's actual environment.
Native C++ harness rules apply to those harnesses, not to unrelated TileLang files.
Keep the user's chosen backend and task scope; use TileFoundry for semantic checks
where applicable and target-device measurements for performance claims.
