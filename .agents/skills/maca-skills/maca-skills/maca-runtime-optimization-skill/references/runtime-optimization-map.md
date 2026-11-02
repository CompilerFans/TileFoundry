# MetaX GPU Runtime Optimization Map

## Source Base

- Primary runtime source: `maca-skills/maca-runtime-api-skill/references/mxmaca_runtime_api_reference_cn_v03.txt`
- Programming guide source: `maca-skills/maca-runtime-api-skill/references/mxmaca_runtime_api_programming_guide_cn_v13.txt`
- Compiler switch reference: `maca-skills/maca-mxcc-compiler-guide-skill/references/mxcc_compiler_user_guide_cn_v05.txt`

## Quick Routing

- default stream semantics: Runtime API V03 page `14`-`15`
- `MACA_API_PER_THREAD_DEFAULT_STREAM`: Runtime API V03 page `14`；按编译期宏处理，不按运行时环境变量处理
- `mcStreamNonBlocking`: Runtime API V03 page `14`, `45`
- `mcDeviceGetStreamPriorityRange`: Runtime API V03 page `30`
- `mcStreamCreateWithPriority`: Runtime API V03 page `46`
- `mcStreamWaitEvent`: Runtime API V03 page `55`
- `mcEventElapsedTime`: Runtime API V03 page `64`-`65`
- `mcEventDisableTiming`: Runtime API V03 page `65`
- Occupancy APIs: Runtime API V03 page `58` onward
- `mcMemcpyAsync`: Runtime API V03 page `87` onward

## Search Commands

```bash
rg -n "default-stream|legacy|per-thread|MACA_API_PER_THREAD_DEFAULT_STREAM" maca-skills/maca-runtime-api-skill/references/*.txt maca-skills/maca-mxcc-compiler-guide-skill/references/*.txt
rg -n "mcStreamNonBlocking|mcStreamCreateWithPriority|mcDeviceGetStreamPriorityRange|mcStreamWaitEvent" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n "mcEventElapsedTime|mcEventDisableTiming" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n "pageable|pinned|mcMemcpyAsync" maca-skills/maca-runtime-api-skill/references/*.txt
rg -n "capture|mcStreamBeginCapture|mcStreamEndCapture" maca-skills/maca-runtime-api-skill/references/*.txt
```

上述命令假设从仓库根目录或安装后的 skill 根目录执行；路径不匹配时先定位实际 `maca-runtime-api-skill/references/` 位置。

## Response Pattern

- 先定位串行化来源，再给 API 建议
- 优先事件计时和 stream 依赖，不优先全局同步
- 对 overlap 场景必须提 host memory 类型和 stream 类型
- 如果问题实质是 kernel 数据流或访存，显式转到 `maca-kernel-optimization`
