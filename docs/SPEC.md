# 契约规范 · fitness_plan_feats

## 1. SQLite WAL 持久化表

`PulseSqliteVault` 在 `PRAGMA journal_mode=WAL` 下维护三张核心表：

1. `profile_view_versions`：`view_name`（主键）、`cas_token`（CAS 乐观锁版本）、`valid_from_ts` / `valid_to_ts`（半开有效时间区间 `[from, to)`）、`view_config_hash`（SHA-256）、`spec_blob`、`active_flag`、`modified_ts`。
2. `pulse_audit_trail`：`audit_id`、`member_id`、`view_name`、`view_config_hash`、`fallback_tier`、`ood_flagged`、`leakage_blocked`、`imputed_count`、`cache_generation`、`packet_json`、`created_ts`。
3. `coach_snapshot_index`：`packet_id`、`view_config_hash`、`batch_width`、`bundle_json`、`written_ts`。

## 2. 多级新客与漂移兜底层级

| 层级标识 | 触发条件 | 输出向量策略 |
|---|---|---|
| `TIER_0_MATURE_LIVE` | 成熟会员且无 OOD 漂移 | 直接输出归一化心率画像向量 |
| `TIER_1_ROOKIE_SPARSE_BLEND` | 会员注册天数或有效训练次数未达阈值 | 实测向量与年龄段先验按会话数线性混合 |
| `TIER_2_AGE_BRACKET_PRIOR` | 训练记录为空或传感器全缺失守卫触发 | 切换至确定性年龄段静息心率/区间先验向量 |
| `TIER_3_OOD_SAFE_FALLBACK` | 心率区间 JS 散度或 Z 半径超出阈值 | 80% 锚定先验 + 20% 实测向量安全限幅输出 |

## 3. 跨模块哈希失效链

当 `pulse_schema_vault` 升级或切换心率画像视图并产生新的 `view_config_hash` 时，`FitnessFeatureOrchestrator.broadcast_view_hash()` 立即清空 `cardio_zscore_norm`、`rookie_tier_fallback` 与 `plan_vector_compiler` 的内存缓存并递增 `cache_generation`，最终落盘至 `pulse_feat_audit`。广播在单一 `RLock` 下串行执行，各模块缓存读写亦各自持锁，且计算完成后回写缓存前重校验绑定哈希，保证并发更换视图时旧缓存同步失效、不回插。

## 4. 单通道传感器飙升检出口径

针对"穿戴设备单通道静息心率飙升而其余通道正常"的场景，系统按以下口径裁定，避免"单通道越线即强降级误伤熟客"与"只看四维合成半径被限幅漏检"两个极端：

1. **检出**（`cardio_zscore_norm`）：逐步计算各通道人群 z；恰好一个受监通道（`resting_hr_bpm` / `rmssd_ms` / `vo2_max_mlkg`）`|z| ≥ spike_z_threshold`（默认 4.0）且其余受监通道 `|z| < spike_normal_band`（默认 3.0）时，该步标记为单通道飙升步。多通道同时越线仍走合成半径/JS 散度 OOD 路径。
2. **裁定**（`rookie_tier_fallback`）：飙升步数 `< spike_persistent_min_count`（默认 2）或占比 `< spike_persistent_min_ratio`（默认 50%）判为**偶发**——仅隔离（quarantine）飙升步、以干净步重算画像向量，会员档位不因偶发佩戴松动而降；达到双阈值判为**持久**——标记 OOD 并强降 `TIER_3_OOD_SAFE_FALLBACK`，防止异常设备误推高强课。隔离后无干净步时按 `TIER_2_AGE_BRACKET_PRIOR` 兜底。
3. **编译**（`plan_vector_compiler`）：被隔离步在池化中 `workout_mask=0`、不计入 `pooled_workout_mean`；全部缺失守卫触发时全部步视为异常隔离。异常样本不得泄漏进课程特征，裁定依据（`trigger_codes`、`quarantined_workout_ids`）写入决策、编译包行与 SQLite 审计 `packet_json`。
4. **缓存键**：`cardio_zscore_norm` 特征缓存键包含训练心率 `session_hr_bpm`（连同 `workout_id` 及其余三通道），仅训练心率变化的样本不得命中陈旧缓存。
