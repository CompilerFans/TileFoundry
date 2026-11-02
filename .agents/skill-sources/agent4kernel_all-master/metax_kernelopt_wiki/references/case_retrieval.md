# 外部案例检索

`maca_operator_skill` 可以读取外部案例摘要来辅助优化。

## 使用时机

- 阶段 1 理解后：根据 family、operator、dtype、layout 和已知规模线索检索案例。
- 阶段 5 性能瓶颈后：根据 family、bottleneck、strategy、dtype、layout 检索案例。
- 每次检索只返回达到相关阈值的 top3；低于阈值视为完全不相关。

## 检索约束

- 每次最多引入 3 个案例摘要。
- 不按单一字段硬过滤，但必须满足相关阈值；低于阈值时宁愿返回空结果，也不要引入弱相关参考。
- 检索结果按相关性分层：`strong` 可作为主要候选策略来源，`analogy` 只能作为类比参考；不返回 `low` 结果。
- 案例摘要不能替代当前任务的黑盒验证，也不能突破 `references/verification.md` 的优化边界。
- 不把案例路径、case id 或详细 evidence 写入 family / issue reference 文档。

## 默认命令

```bash
使用可用的案例检索工具，按 family、bottleneck、dtype、layout 检索 top3 案例摘要。
```

Provider 规则：

- `auto`：优先调用 Obsidian 插件接口；不可用时 fallback 到仓库内 `references/cases` 文件扫描。
- `obsidian`：只使用 Obsidian 插件接口；需要 `OBSIDIAN_API_URL` 和 `OBSIDIAN_API_TOKEN`（或显式 CLI 参数）。
- `file`：只扫描本地 markdown case 文件。
