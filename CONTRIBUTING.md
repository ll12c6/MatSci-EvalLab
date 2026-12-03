# 协作与主分支保护

本仓库由 `ll12c6` 维护。仓库公开也不会授予他人写入权限；浏览、克隆和提交 PR 不会直接改变主分支。

## 修改流程

1. 先明确本次修改范围。自动化助手按 [AGENTS.md](AGENTS.md) 操作；询问进度或下一步计划不构成修改授权。
2. 在独立分支完成修改，检查差异，并运行与改动相关的验证。
3. 推送到本仓库的分支并创建 PR，说明目的、修改范围和验证结果。
4. 由维护者决定合并；助手只有在当前指令已明确覆盖合并时才能代为操作。

技术文档、代码、实验配置和可核验的结果摘要保存在仓库中；个人展示材料不纳入项目。保留上游来源说明与实验限制。

## main 的保护要求

- 必须通过 PR 合并，管理员同样受此约束。
- 禁止直接推送、强制推送和删除主分支。
- 合并前必须解决 PR 中的讨论。
- 当前仅有一名维护者，不要求额外审批人数或代码所有者审批，避免无法审批自己的 PR。
- 当前没有必需的 CI 状态检查，也不启用自动合并。PR 门槛不等于已经通过自动测试。

上述要求需要在 GitHub 设置中启用，单独提交本文件不会产生服务器保护。GitHub Free 的公开仓库支持分支保护；个人私有仓库需要 GitHub Pro。实际状态以 [分支设置](https://github.com/ll12c6/MatSci-EvalLab/settings/branches) 为准，行为说明见 [GitHub 分支保护文档](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。

服务器保护不影响本地正常编辑。仓库所有者仍有管理设置的权限，助手不得为了完成任务而关闭或绕过保护。

## 上游与远程地址

本项目独立维护于 `ll12c6/MatSci-EvalLab`；原项目来源见 [UPSTREAM.md](UPSTREAM.md)。推送目标为 `origin`。当前工作区的 `upstream` 仅用于读取，推送地址为 `DISABLED`。远程配置属于本地 Git 设置，不会自动随克隆传播。

## 本地防误推保护

本工作区通过 `core.hooksPath=.githooks` 启用了 [pre-push 钩子](.githooks/pre-push)，在推送前阻止任何对远端 `main` 的更新或删除，普通开发分支可正常推送。

新克隆需在 VS Code 内置终端运行 `git config --local core.hooksPath .githooks` 才能启用。已有自定义钩子时应先整合，不能直接覆盖其配置。本地钩子用于防误操作，可被关闭或绕过，不能替代 GitHub 服务器保护。
