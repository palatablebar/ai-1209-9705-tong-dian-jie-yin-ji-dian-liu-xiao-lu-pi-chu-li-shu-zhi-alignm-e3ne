# 接口与数据契约规范 (`SPEC.md`)

## 1. 采样数据契约 (`CellTelemetry`)

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_id` | `str` | 唯一采样编号，作为确定性归约排序主键 |
| `cell_id` | `str` | 电解槽编号 |
| `busbar_bank` | `str` | 所属母排槽段编号 |
| `shift_id` | `str` | 生产班次编号 |
| `shift_seq` | `int` | 单调递增班次序号，用于时间窗边界隔离 |
| `is_padding` | `bool` | 是否为整流微批对齐填充槽位 |
| `cathode_amp` | `float` | 阴极极板电流（A），`<= -9000.0` 或非有限值视作传感器失效 |
| `cell_voltage_mv` | `float` | 槽压（mV），`<= -9000.0` 或非有限值视作传感器失效 |
| `acid_gpl` | `float` | 硫酸浓度（g/L） |
| `cu_gpl` | `float` | 铜离子浓度（g/L） |
| `electrolyte_temp_c` | `float` | 电解液温度（°C） |
| `target_eff_pct` | `float \| None` | 实测阴极电流效率（%），缺失时仅做统计与短路巡检 |

## 2. 参数规程契约 (`PolicyVersion`)

- `version_id` (`str`)：规程版本号（如 `pol-v1`）
- `amp_baseline` (`float`)、`amp_scale` (`float` > 0)：电流居中基准与缩放尺度
- `voltage_baseline_mv` (`float`)、`voltage_scale_mv` (`float` > 0)：槽压居中基准与缩放尺度
- `acid_ref_gpl` (`float`)、`cu_ref_gpl` (`float`)、`temp_ref_c` (`float`)：电解液化学参考点
- `l2_lambda` (`float` >= 0)：L2 正则惩罚系数
- `learning_rate` (`float` > 0)、`lr_decay` (`float` >= 0)、`grad_clip_norm` (`float` > 0)：优化超参
- `short_voltage_mv` (`float`)、`short_amp_ratio` (`float`)：短路槽压上限与电流比下限
- `parity_tol` (`float` > 0)：归约前后及五态数值一致性容差

## 3. CLI 命令契约 (`python3 -m cathode_eff_batch.cli`)

| 子命令 | 参数 | 输出 |
|---|---|---|
| `demo` | `--db`（可选，默认内存库） | JSON 诊断摘要（五态最大偏差、隔离短路槽、检查点权重、提交状态） |
| `bench` | `--items` (默认 1500)、`--batch-size` (默认 50) | JSON 性能基准（耗时、吞吐、P95 批时延、`tracemalloc` 峰值内存、五态偏差、续传链路径耗时/峰值内存/线性比与链路对齐偏差） |
| `fault-replay` / `fuzz` | `--seed` (默认 42) | JSON 故障回放验证报告（大偏移抵消、零方差、超前班次、回滚冻结、乐观锁冲突、幂等重放、链路乱序对齐、回滚作废未封口链、断点接续恢复） |
| `serve` | `--host` (默认 `0.0.0.0`)、`--port` (默认 `8000`)、`--db` | 启动标准库 `ThreadingHTTPServer` |

## 4. HTTP API 契约

- `GET /healthz`：健康检查，返回 `200` 及当前激活规程版本与 `lock_rev`。
- `GET /routes`：返回全部已注册端点列表。
- `GET /api/v1/cathode/state`：返回当前激活规程参数、最新检查点权重向量、偏置、步数、`lock_rev`、活跃班次序号及累计提交/隔离/撤回统计与各状态续传链计数。
- `POST /api/v1/cathode/batches`：接收批次 JSON（含 `batch_id`、`shift_id`、`shift_seq`、`batch_size`、`expected_lock_rev`、`policy_version`、`samples`），执行完整对账与持久化提交。版本过期、乐观锁冲突或同单异荷返回 `409`；参数非法返回 `400`。
- `POST /api/v1/cathode/policies/rollback`：接收 `{target_version, reason}`，回滚激活规程并冻结过期提交、作废旧版未封口续传链，返回冻结计数、作废链路 `voided_chain_ids` 与恢复后检查点摘要；未知版本返回 `404`。
- `GET /api/v1/cathode/audit`：返回近期批次提交流水、短路隔离事件、陈旧冻结批次、作废续传链清单及对账偏差明细。
- `POST /api/v1/cathode/chains`：建立跨班分段续传链，载荷含 `chain_id`、`shift_id`、`shift_seq`、`expected_banks`（非空母排段数组）、可选 `batch_size`；相同参数重复建链幂等，参数冲突返回 `409`。
- `GET /api/v1/cathode/chains/{chain_id}`：返回链路效率预警预览与系统封口裁定（见第 5 节）；未知链路返回 `404`。
- `POST /api/v1/cathode/chains/{chain_id}/segments`：追加母排分段，载荷含 `segment_id`、`segment_seq`、`busbar_bank`、`samples`；返回去重结果、预警预览及（齐备时）自动封口提交报告。同段异荷、链已封口/作废返回 `409`。
- `POST /api/v1/cathode/chains/{chain_id}/seal`：显式请求封口落账；整班未齐备返回 `409`，已封口/已作废返回 `409`。
- 未匹配路径统一返回 `404`。

## 5. 续传链契约（`shift_chain_linker`）

### 5.1 链路与分段

- 链路以 `chain_id` 唯一标识一个生产班次的跨轮续传会话，建链时绑定激活规程版本、锚点检查点（权重/偏置/步数/`lock_rev`）与期望母排段集合。
- 分段按 `segment_id` 幂等：同段同载荷重放返回 `idempotent_replay=true`；同段异载荷判 `ChainConflictError`。
- 样本按 `sample_id` 在链内全局去重：重传采样（含换 `segment_id` 重发）计入 `dropped_duplicates`，不重复进入统计与梯度累积。
- 链路状态机：`open` → `sealed`（整班齐备封口落账）或 `void`（规程发布/回滚作废）；终态链路拒绝一切追加。

### 5.2 效率预警预览（`ChainPreview`）

| 字段 | 说明 |
|---|---|
| `status` / `decision` | 链路状态与系统裁定：`pending`（等待母排段）、`ready_to_seal`（齐备可封口）、`sealed`、`void` |
| `expected_banks` / `arrived_banks` / `missing_banks` / `coverage_ratio` | 齐备度跟踪 |
| `segment_count` / `stored_records` / `dedup_dropped` | 分段数、去重后留存样本数、重传丢弃数 |
| `valid_count` / `labeled_count` / `mean_loss` | 有效样本、带标签样本与锚点模型均方损失（预警指标，未封口不落账） |
| `raw_amp_mean/std` / `raw_voltage_mean/std` | 链内有效样本的原始电流/槽压矩 |
| `received_segment_ids` | 已收分段清单，供发送端断点续传比对 |

### 5.3 封口与对齐保证

- 系统在 `expected_banks` 全部送达时自动封口：对去重后全班样本按规范序重跑分片/参考双路径对账与短路仲裁，以当前激活检查点为锚单次落账（`batch_id = chain_id`）。
- 乱序送达、重传、整流空槽与超前班次屏蔽下，分段链与单段链封口结果逐位一致，与整班直算结果偏差不超过 `parity_tol`。
- 规程发布或回滚后，旧版本未封口链路立即作废（`void`），作废清单进入审计摘要 `voided_chains` 与回滚结果 `voided_chain_ids`。
