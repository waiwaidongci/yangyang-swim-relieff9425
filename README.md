# 游泳接力交棒复盘取景

清浦区竞技游泳队四名教练的接力录像组的纯后端工作流。每次交棒同时采集触壁板和出发端影像，教练复核提前、合拍和偏晚起跳。全量标注要逐帧读取，单看全队相关性容易抵消提前和偏晚的差异，换泳道后单一取景经验也难复用。把能区分交棒类型的录像字段和留队员测试结果交给录像组，再按看带工时选下一堂训练必记字段。

## 本机启动

```bash
cp .env.example .env
python3 -c 'import pathlib,secrets; p=pathlib.Path(".env"); s=p.read_text(); p.write_text(s.replace("replace-with-a-random-string-of-32-or-more-characters",secrets.token_hex(32))); p.chmod(0o600)'
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18292/healthz
curl --fail http://127.0.0.1:18292/api/workflow
```

直接访问 API 使用端口 19292，通过网关使用 18292，PostgreSQL 映射至 17792。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `relay-video-exchange-r03.json` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-swim-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/relay-exchange-trials` 定位 `relay-video-exchange-r03.json`。自有批次通过 `POST /api/relay-exchange-trials` 以名称和 JSON 行导入。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。该结果的 `handoff.review_ids` 列出待复核项。
5. 审核员检查 ReliefF 特征选择 指标 `holdout_balanced_accuracy`。门槛为 ≥ 0.78，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18292/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-swim-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 容量约束交接

审批通过后，`GET /api/runs/{id}/release/relay-capture-budget?capacity=5` 生成本班次计划。
容量接受 0–500 的整数。容量为 0 时交接项为空，同时保留本批的需求摘要。下游可用返回的输入 SHA-256 定位源批次。

把同一小队的录像留在单侧，避免同组交棒方式同时进入选择和验证。观察值按训练极差缩放。对每条训练记录，在自己的交棒类型和其余两类中分别找 k 个最近邻。权重减少同类距离，增加异类距离，异类贡献按训练先验条件加权。采用 Kononenko 的多分类 ReliefF 规则，距离用逐字段绝对差求和。最终交接得分最高且为正的至多三个字段。以五近邻在从未用于选择的小队上做验证，指标是三类召回率的平均值，并返回全字段对照。

录像组可提交以五分钟为单位的字段标注预算。计划在至多三个获选字段中找出总权重最大的可负担组合，返回取景设备、标注动作、已用和剩余分钟及推迟字段。字段的标注时间因出发台时间戳、身体动作或录像帧取样而异。

用 12 支模拟小队和 180 条交棒记录检查整队隔离、三类覆盖和预算组合。缺少类型或任一组训练邻居不足会拒绝计算。对同一批乱序重算应得到同一排名。零预算时计划为空。

## 缺项鲁棒定类与标注账本

审批通过的运行可在 `/api/runs/{run_id}/annotation/ledger` 开立标注账本，仅接受 ReliefF 获批字段。账本建立时为每个缺项组合（含全标注空基线）做整队留一复验：把留队记录的组合字段视为缺失，悬判（缺项在原量程内无法保证同判）计错，只有三类平均召回率仍 ≥ 0.78 的组合才采纳。

- **最坏读数同判才签**：缺失获批字段在 `contract` 原量程内任意取值。L1 距离对每个缺失坐标是线性的，故用区间算术精确求出每个训练邻居距离的上下界；某标签只有在仍凑得齐至少两个可进入五近邻的同类点时才算可能。该包络是可靠（sound）而非最紧的——只会更谨慎地悬判，绝不隐藏任何真实可达标签，因此一旦判定可签，就保证原量程内任意填充同判。
- **坏片流水账**：晚到坏片经 `POST .../bad-clips` 入账。未领取的任务直接置 `void` 撤下、不占工时；已领取的任务转 `bad_pending`，保留预留分钟，等 `consumption` 回报实耗后再结清（释放全额预留、登记实耗）。
- **并发与重试**：每个账本事务以 `SELECT ... FOR UPDATE` 串行化，坏片登记与领标按确认先后写入 `ledger_events`。领标带幂等 `claim_key`，`task_claims.claim_key` 全局唯一；同键重试返回原预留且不重复占工时，换任务复用同键则被拒绝。
- **按剩余工时重排**：`GET .../plan` 以"补完某观测全部开放任务"为背包项，只纳入留验采纳且该观测最坏包络可同判的组合，在剩余分钟内最大化可签交棒数，并列时按字典序确定性排序。
- **判定照存**：`POST .../signings/{observation_ref}` 仅在可同判时冻结不可变快照（当时读数、五近邻或距离区间依据、数据集 SHA-256、门槛），重复签署返回 409；可经 `GET .../signings` 按交棒回读。

账本写操作限 analyst，签署与事件审计限 reviewer。容量单位为分钟（0–2500），字段标注时长取 `CHANNELS` 中五分钟块的整数倍。

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `squad` | 类别字符串 |
| `lead_sync_ms` | -300–300 |
| `stance_drift_cm` | -40–40 |
| `arm_timing_ms` | -400–400 |
| `body_angle_deg` | 0–120 |
| `light_index` | 0–100 |
| `splash_area` | 0–100 |
| `approach_speed_mps` | 0–5 |
| `outcome` | 类别字符串 |

调优字段为 `neighbors`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛和样本。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发可在宿主机运行 Python 3.11。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
