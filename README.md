> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 铜电解阴极电流效率批处理数值对齐与批不变服务 (`cathode_eff_batch`)

基于 Python 3.11 纯标准库实现的铜电解精炼槽群阴极极板电流与槽压批处理建模与短路槽隔离系统。系统在逐条、微批、整批、乱序重排与母排槽段分片归约五种执行路径下保持数值对齐一致，并通过 SQLite WAL 参数版本账本支持检查点持久化、幂等提交、乐观锁校验与版本回滚隔离。针对按母排段分批报送、跨轮续传的场景，系统提供跨班分段续传链与断点接续：乱序送达与重传采样按 `sample_id` 去重，整流空槽与超前班次自动屏蔽，整班齐备后由系统裁定封口时机单次落账，结果与整班一次报送数值对齐；参数发布或回滚后旧版未封口分段立即作废。

## 快速开始

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路诊断演示
PYTHONPATH=src python3 -m cathode_eff_batch.cli demo

# 运行线性时延与内存基准
PYTHONPATH=src python3 -m cathode_eff_batch.cli bench --items 1500 --batch-size 50

# 运行边界故障回放验证
PYTHONPATH=src python3 -m cathode_eff_batch.cli fault-replay

# 启动 HTTP 诊断服务
PYTHONPATH=src python3 -m cathode_eff_batch.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18394/healthz
```

## 目录结构

- `src/cathode_eff_batch/tankhouse_ingest/`：电解槽电流/槽压批次接入、分片切分与填充槽位标记
- `src/cathode_eff_batch/electrolyte_norm/`：硫酸/铜离子浓度与电流特征缩放、失效传感器过滤与零掩码
- `src/cathode_eff_batch/busbar_shard_agg/`：母排槽段分片统计汇总与批不变并行归约
- `src/cathode_eff_batch/amp_weight_stepper/`：阴极电流效率模型 L2 正则化梯度累积、范数裁剪与衰减步进
- `src/cathode_eff_batch/shortcell_quarantine/`：短路槽异常隔离与跨批一致性阈值裁决
- `src/cathode_eff_batch/refinery_ckpt_db/`：SQLite WAL 参数版本账本、检查点快照、幂等提交、乐观锁回滚与续传链持久化
- `src/cathode_eff_batch/shift_chain_linker/`：跨班分段续传链路、样本级重传去重、断点接续恢复与系统裁定封口时机
- `src/cathode_eff_batch/cathode_reconciler/`：归约前后一致性对账、链路封口编排与审计摘要输出
- `src/cathode_eff_batch/amp_bench_suite/`：五态等价对拍验证器、链路对齐验证与线性性能基准
- `tests/`：各业务模块与 HTTP/CLI 接口单元测试
- `docs/`：架构设计文档 (`DESIGN.md`) 与接口契约规范 (`SPEC.md`)
