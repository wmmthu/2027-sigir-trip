# 阶段 W-A 盲验证清单（BLIND_MANIFEST）

登记：PREREG.md「阶段 W」条（2026-11-21 约 00:44 UTC 在本地写入，早于数据下载；**未在外部打时间戳**——首次推送到 HF 是 02:16 UTC，晚于结果）。类目在打开数据前选定（当日向用户提议的 Office_Products、Pet_Supplies）。

## 冻结的代码（SHA-256；与上卡运行的 dg_src_w.tgz 内容一致）
```
d5ddb89ac39263d01b6d1134ed051142b2b5680559164b0b23fcd77a4d29a075  dg_src_w.tgz
9ff826a0b1880ad18d7b60b8a3f5dc68ea85be999ad32be58fa5ac1c255a915a  deltagate_src/train.py
98f9e9016e05186302345b06d12c9eed2bfbd1119537495143a1c6a9e71ee792  deltagate_src/data_adapter.py
6007c1c0ee8fbd4070dabbef7eb9f478795d9a60072292639fdb9b684ca14482  deltagate_src/src/hybrid_emb.py
ce3e5b478531979a739291a09490aa0d0a723f79088011bbbca7222457496f05  paper/run_w.sh
4e32bd7850110e39eb51858291a8eed8dcc90b70ae96562c964002ef4f2f7d52  preprocess_amazon2018.py
a5beda88b4785de1763da72a64090bc6c11d69d07204254fddb8f9e5cbbd260f  paper/build_text_emb.py
e5d6b4da1b0f08b7d4f664f3f006cd3e1d15cf5c6380598c4193e6f8025d791e  paper/pop_rank_w.py
9095d3623cbd01d0858784a85c34f6dbd4a1e6bb9b8b66e1827fc595b1513850  paper/make_tables_v4.py
```
选择规则在 make_tables_v4.py 的 select()/select_wp()（V2 定稿后未改）；make_tables_w.py 在结果返回后只增加了报告字段（表 1 数据行、子组统计），未改选择与检验。

## 原始数据（Amazon 2018，mcauleylab.ucsd.edu，2026-11-21 00:44 UTC 下载；SHA-256）
```
325277af44e0566f21a6e03022f83b030e8e6e94300a0f7a2ae58490062d8670  Office_Products_5.json.gz
ac355c43d0541d70dcedd8d7d3ffbd738f0debeef9a5debfd5e7691af26019ea  Pet_Supplies_5.json.gz
6912cdf3edf0e36520cf8cfb4ec1f87542423021a48459dbb66193b1c2a1382d  meta_Office_Products.json.gz
6472efc500f5c95e0c3770db00623121d0f1db9005e8dfda14f7232cf54a76f0  meta_Pet_Supplies.json.gz
d5f77b88117a1000f491b5a6cf313c5be31b52acfa879b92a4b9b6c9cc584265  amazon_office_products_processed.pkl
09d9383354de6cea2b6472f2b4fe36a3c11af655cdee73cf2525b4e8413c1a8e  amazon_pet_supplies_processed.pkl
038142d0142f3ebb9ced54188a84354531349684285fd9edb89538e25e62d625  text_office_products.npy
a53aaded76e2e5a593eb9e5c293a65938a8d022fac7a295cd2bf5351d8a545a4  text_pet_supplies.npy
```

## 运行记录（每个 job 只跑一次；卡上日志时间为卡本地时钟）
```
office_products vs_bb_train 2026-11-21 01:44:43 UTC 修改时间; 85 行
office_products vs_bbtext_train 2026-11-21 01:44:45 UTC 修改时间; 97 行
office_products trip1 2026-11-21 01:44:37 UTC 修改时间; 37 行
office_products bb1 2026-11-21 01:44:29 UTC 修改时间; 32 行
office_products nocalib1 2026-11-21 01:44:33 UTC 修改时间; 36 行
office_products static1 2026-11-21 01:44:35 UTC 修改时间; 37 行
pet_supplies vs_bb_train 2026-11-21 02:14:39 UTC 修改时间; 113 行
pet_supplies vs_bbtext_train 2026-11-21 02:14:39 UTC 修改时间; 115 行
pet_supplies trip1 2026-11-21 02:14:37 UTC 修改时间; 37 行
pet_supplies bb1 2026-11-21 02:14:34 UTC 修改时间; 32 行
pet_supplies nocalib1 2026-11-21 02:14:35 UTC 修改时间; 36 行
pet_supplies static1 2026-11-21 02:14:36 UTC 修改时间; 37 行
```
卡：Office [instance]、Pet [instance]（ops/vast-instances.json），运行结束即销毁，无重跑。

---

# 阶段 X-B 盲验证清单（新物品占比高的类目）

登记：PREREG.md「阶段 X」条，2026-11-21 17:05 UTC 推送到 HF（commit "PREREG stage X ... registered before any run"），**早于**候选数据描述量的计算与任何模型运行——这次预注册有外部时间戳（HF commit 时间）。

## 候选与选择（规则：选择半边 ≥365d 用户 ≥1,500 的候选中，取"目标物品在 T 前从未出现"比例最高者；只算描述量，不训练、不评估）
| 候选（Amazon 2018 5-core） | 物品数 | 选择半边 ≥365d 用户 | ≥365d 新物品目标占比 |
|---|---|---|---|
| Cell_Phones_and_Accessories | 48,186 | 12,405 | **33.6%** ← 选中 |
| Electronics | — | 61,552 | 21.2% |
| Arts_Crafts_and_Sewing | 22,931 | 2,817 | 10.3% |
| Patio_Lawn_and_Garden | 32,918 | 7,033 | 9.4% |
| Musical_Instruments | 10,620 | 1,514 | 9.0% |
| Tools_and_Home_Improvement | — | 16,011 | 6.9% |
| Automotive | 79,437 | 10,984 | 6.8% |
| Home_and_Kitchen | 189,172 | 51,662 | 5.8% |

（原始数字：`results/x/blind_select.json`，由 `paper/select_blind_x.py` 生成；11-21 会话算了前两个，11-22 02:00–02:45 UTC 补完其余。Cell_Phones 第一次预处理被中断写坏，删除后用同一脚本重做。）
选定后才下载元数据（2026-11-22 02:15 UTC）并构建文本向量（覆盖率 99.97%）。

## 冻结的代码（与阶段 W-A 完全相同：上卡的是同一个 dg_src_w.tgz 和 run_w.sh）
```
d5ddb89ac39263d01b6d1134ed051142b2b5680559164b0b23fcd77a4d29a075  frozen/dg_src_w.tgz（内含 train.py 9ff826a0…、data_adapter.py 98f9e901…、src/hybrid_emb.py 6007c1c0…）
ce3e5b478531979a739291a09490aa0d0a723f79088011bbbca7222457496f05  paper/run_w.sh
4e32bd7850110e39eb51858291a8eed8dcc90b70ae96562c964002ef4f2f7d52  preprocess_amazon2018.py
a5beda88b4785de1763da72a64090bc6c11d69d07204254fddb8f9e5cbbd260f  paper/build_text_emb.py
e5d6b4da1b0f08b7d4f664f3f006cd3e1d15cf5c6380598c4193e6f8025d791e  paper/pop_rank_w.py
9095d3623cbd01d0858784a85c34f6dbd4a1e6bb9b8b66e1827fc595b1513850  paper/make_tables_v4.py（选择规则 select()/select_wp()）
7ff76a385ebe09cd6e86a418c96bd039bf6e25f676e0c954f03b0edd94d992a1  paper/make_tables_w.py
674cef5d5b7a9e2c29d15dfb7d5b9d70fac1abc21970549653dfe93bcddf9571  paper/select_blind_x.py
d2dfa4a03cd57ce6a49e0e583baa1e7af138f06cf0cca0e1cccfb640d3dc5dde  paper/vast_xb.sh（上卡脚本；卡上再算一次 tgz 与 run_w.sh 的哈希存 frozen_sha.txt）
```
作业：texttrain trip1 nocalib1 static1 ∥ bbtrain bb1（与 W-A 相同）；WindowPop 名次用 pop_rank_w.py 在本机算。

## 原始数据（mcauleylab.ucsd.edu；SHA-256）
```
d857e6bc4d9509d4d971b91e3930402c2cff9d75f4b99102b58c858995cfd17e  Cell_Phones_and_Accessories_5.json.gz（2026-11-21 17:05 UTC 下载）
65a60a068210553858c82ec1d3ceacdddb69eb9646bcc3a3b1aaa224445d153c  meta_Cell_Phones_and_Accessories.json.gz（2026-11-22 02:15 UTC 下载）
eef025a06f28fadc5b8914ef007d88de457e97a7d727e23cb6ebf6443bf86935  amazon_cell_phones_processed.pkl
204e908cb91b9d19ca8d8e3714e36ac682e0f9b93c4eeede7547e306f1c11fbf  text_cell_phones.npy
```

## 运行记录
卡 [instance]（RTX 3060，2026-11-22 02:46 开卡，03:22 销毁），每个作业只跑一次，无重跑。卡上核对的冻结代码哈希：
```
d5ddb89ac39263d01b6d1134ed051142b2b5680559164b0b23fcd77a4d29a075  dg_src_w.tgz
ce3e5b478531979a739291a09490aa0d0a723f79088011bbbca7222457496f05  run_w.sh
```
各作业日志（卡上修改时间、行数）：
```
cell_phones_bb1.log 2026-11-22 03:10:20 UTC 修改时间; 38 行
cell_phones_nocalib1.log 2026-11-22 03:20:07 UTC 修改时间; 42 行
cell_phones_static1.log 2026-11-22 03:21:25 UTC 修改时间; 43 行
cell_phones_trip1.log 2026-11-22 03:19:19 UTC 修改时间; 43 行
cell_phones_vs_bb_train.log 2026-11-22 03:08:20 UTC 修改时间; 87 行
cell_phones_vs_bbtext_train.log 2026-11-22 03:14:35 UTC 修改时间; 96 行
streamA.log 2026-11-22 03:21:25 UTC 修改时间; 5 行
streamB.log 2026-11-22 03:10:21 UTC 修改时间; 3 行
```
判定（`paper/make_tables_xb.py` → `results/x/xb/XB_SUMMARY.md`）：主结论 confirmed、文本通路 confirmed、校准 confirmed（4 项 Holm p 均为 0.0008）。
说明：本机算 WindowPop 名次的冻结脚本 pop_rank_w.py 会打印报告半边 WindowPop 的 Hit@10（与 W-A 相同行为）；该数字在 TRIP 结果出来前已可见，但不涉及任何 TRIP 选择。

---

# 阶段 Y 盲验证清单（Electronics；第三次盲验证，公开预注册）

登记：PREREG.md「阶段 Y」条。本清单的运行前部分与 PREREG.md、冻结代码包一起，**在任何 Electronics 运行之前**推送到公开 HF 数据集仓库 `[anonymized public repository]`（commit 时间为外部可验证时间戳）。
已看过的 Electronics 信息：只有阶段 X-B 选择时算的两个描述量（选择半边 ≥365d 用户 61,552 人，新物品目标占比 21.2%）。未训练、未评估任何模型；元数据未下载。
冻结代码：与 X-B 完全相同（frozen/dg_src_w.tgz d5ddb89a…、paper/run_w.sh ce3e5b47…，其余哈希见上文 X-B 节）。

## 原始数据（SHA-256）
```
d35dca9fc5e506de2f498f884581ac0e3ba59221da47efdb5ae5e13478193527  Electronics_5.json.gz（2026-11-21 17:05 UTC 下载）
765b4b6f53dbc59b0c70c0d7204a375c323998dafb44f0472a09454fc03afa7b  amazon_electronics_processed.pkl（2026-11-22 02:00 UTC 预处理）
```
6692a635a88fa47aefb8ae89e40238d4152143d9edbbf6bd48cb062a366a24f9  meta_Electronics.json.gz（2026-11-22 07:51 UTC 公开推送后下载）
8f4472c9807ac575d81ada4cefdd2f7ded29ebc2bba834c4a428c87e09c11f42  text_electronics.npy（覆盖率 99.9%，09:55 UTC 构建）
```
（上一行以前的哈希块在公开推送时已给出；本段为运行前补记。）

## 运行记录
- 卡 [instance]（RTX 3060），10:19 开卡；卡上核对冻结包哈希一致（`results/x/y/frozen_sha.txt`）。流 A（texttrain→trip1→nocalib1→static1）16:51 结束，流 B（bbtrain→bb1）15:00 结束；每个作业只跑一次，无中断、无重跑。
- 17:33 UTC 拉回结果；17:50 先推送私有 HF（commit 10949c22），之后才运行判定脚本 `paper/make_tables_y.py`（= `make_tables_xb.py` 只改类目/目录/输出名）。
- **判定（预注册规则）：主结论 确认；文本通路 不确定；校准 不确定。** 报告半边 ≥365d n=61,338（新物品目标 21.0%）Hit@10：TRIP 0.0125 vs ID bb 0.0065（+6.0×10⁻³ [5.1,6.9]，Holm 0.0008）、vs WindowPop 0.0107（+1.8 [0.8,2.7]，Holm 0.0008）、vs ID+pop 0.0117（+0.7 [0.0,1.4]，p=0.039，Holm 0.078）、vs 去校准 0.0125（−0.0 [−0.3,0.2]，Holm 0.73）。预期写的是“文本通路确认”，未达到。
- 输出：`results/x/y/Y_SUMMARY.md`、`y_numbers.json`、`paper/tab_y.tex`。
