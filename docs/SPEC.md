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
| `bench` | `--items` (默认 1500)、`--batch-size` (默认 50) | JSON 性能基准（耗时、吞吐、P95 批时延、`tracemalloc` 峰值内存、五态偏差） |
| `fault-replay` / `fuzz` | `--seed` (默认 42) | JSON 故障回放验证报告（大偏移抵消、零方差、超前班次、回滚冻结、乐观锁冲突、幂等重放） |
| `serve` | `--host` (默认 `0.0.0.0`)、`--port` (默认 `8000`)、`--db` | 启动标准库 `ThreadingHTTPServer` |

## 4. HTTP API 契约

- `GET /healthz`：健康检查，返回 `200` 及当前激活规程版本与 `lock_rev`。
- `GET /routes`：返回全部已注册端点列表。
- `GET /api/v1/cathode/state`：返回当前激活规程参数、最新检查点权重向量、偏置、步数、`lock_rev`、活跃班次序号及累计提交/隔离/撤回统计。
- `POST /api/v1/cathode/batches`：接收批次 JSON（含 `batch_id`、`shift_id`、`shift_seq`、`batch_size`、`expected_lock_rev`、`policy_version`、`samples`），执行完整对账与持久化提交。版本过期、乐观锁冲突或同单异荷返回 `409`；参数非法返回 `400`。
- `POST /api/v1/cathode/policies/rollback`：接收 `{target_version, reason}`，回滚激活规程并冻结过期提交，返回冻结计数与恢复后检查点摘要；未知版本返回 `404`。
- `GET /api/v1/cathode/audit`：返回近期批次提交流水、短路隔离事件、陈旧冻结批次及对账偏差明细。
- 未匹配路径统一返回 `404`。
