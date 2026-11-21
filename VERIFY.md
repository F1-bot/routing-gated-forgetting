# Verification

This repository does not contain the study records (pre-registration, freeze record, gate, decision and deviation
records, code records) or the original versions of the code files; the code files here are cleaned copies (see
the README). The checks below are possible with the repository alone; the freeze record can be checked with the
records package. The files of the exploratory extension in `extension_5b/` are listed in the last
section.

## Checks with this repository

1. Code tests. `test_c1de_milp.py` and `test_c3_scope.py` refer neither to the study records nor to torch, the
   upstream package or the tokenized data (static check of their imports and file references):

       python -m pytest test_c1de_milp.py test_c3_scope.py

   The other test files need the upstream code (`tools/setup_upstream.py`), torch, the tokenized data or the
   records package; some of them build mock records in a temporary folder. The tests were not run for this
   release build.
2. Data. After rebuilding the tokenized data ([data/README.md](data/README.md)), each file can be compared with
   its SHA-256 value in the table below, for example with
   `python rebuild/verify_bin.py data/dclm/dclm_val.bin --tokens 19999909 --docs 17005 --sha256 <value>`.
3. Tables and figures. The scripts in `paper/v1/scripts/` write the figures, tables and filled values of the paper.
   `fig_arch.py`, `fig_captions.py`, `fig_design.py`, `fig_edge.py`, `fig_entanglement.py`, `fig_exp5b.py`,
   `fig_gap.py`, `fig_repro.py`, `fig_repro_ci.py`, `fill_author.py`, `fill_full.py` and `make_exploratory_values.py`
   run with this repository alone; `fill_full.py` writes `paper/v1/fills/full_fills.tex` for the TeX sources of the
   paper, which are not included. `fill_exp.py` writes the values, tables and filled text of the exploratory extension
   (`data/exp5b_values.json`, `tables/exp5b_*.tex`, `fills/exp_fills.tex`) from `data/mi300x_extension_data.json`,
   `data/exp5b_facts.json` and `data/stageB5b_continual.jsonl` and also reads the TeX sources.
   `fig_c3_single_layer.py` and `fig_c4_per_window.py` verify the original output of the full analysis from the records
   package (its embedded content hash and its `.sha256` file) and stop on the published cleaned copy of
   `results/analysis/analysis_confirm.json`; their published PDF and PNG files are byte-identical to the renders from
   the original output. `fig_crossover.py`, `make_tables.py` and `fill_core.py` read the gate records in
   `paper/v1/data/` and also need the records package. `fig_edge_extract.py` delimits the job segments by the
   last-write times of the G1 job logs, which a git checkout does not keep; with the original times it reproduces every
   published value of `fig_edge_values.json`. `fig_arch_facts.py` reads run outputs under `outputs/` and the TeX
   sources, `make_supplementary_values.py` the G1 gate record and the subset manifests under `outputs/g1/`, and
   `check_paper.py` the TeX sources (with its module `bounds_scan.py`; it also checks the table
   `data/bounds_check.json`); `build_ledger.py` reads the gate records of the records package and the 39 documents
   listed in `scripts/ledger_sources.json`: `run_continual.py` is published, the final pre-registration text and the
   freeze record are in the records package, and the other 36 (34 study and planning documents, placeholder `<workspace>`
   in the published copy, the full text of the preprint and a staging note) are not distributed; its output is published
   as `paper/v1/data/claims_ledger.json`, and `write_ledger_md.py` runs it. These inputs are not distributed; the values
   these scripts wrote are in `paper/v1/data/`.

## Records package

Copies of the study records and of the original files are available from the author on reasonable request. They
can be checked against the SHA-256 values below. To check the freeze record, copy the files of the records
package into the repository root, keeping their paths (the original files replace the published copies), and run

    python tools/verify_release.py

The script runs the frozen freeze check, `freeze_verify()` in `phase6/chain6b_util.py`, without modification:
the content hash of `FREEZE.json`, the amendment hash chain, every referenced record and hash-list file, the code
record against the code files, the plan hash and the re-derivation of the 30 registered parameters. The 13
tokenized data files are taken from their recorded hashes while they are absent and hashed when they are present.
With the records package of 2026-11-21 in place the script ended with exit code 0 and the line

    [verify-release] PASS: frozen check exit code 0; 13 absent data file(s) taken from FREEZE.json, every other file hashed

Exit code 0 means that the record verifies; exit code 23 means that the frozen check reports a failure. Without the
records package the script stops with exit code 2 and the line

    [verify-release] FREEZE.json not found: this check needs the records package (see VERIFY.md)

Exit code 2 means that nothing was checked, not that a check failed. Without the records package a reader can run
checks 1 and 2 and the scripts of check 3 that need no study records, and compare every file marked "unchanged" in
the table below and, after the rebuild, every data file with its SHA-256 value; the other values can be checked only
with the records package.

## SHA-256 values

The table lists the freeze record `FREEZE.json` (file hash), every file that it references, the original versions
of all 172 files of the code record, the other study records, the output files of the core and of the full analysis
(`results/analysis_core/`, `results/analysis/`), the code run after the main queue (`confirm/post_queue/`: acceptance
checks and the launcher of the full analysis) and the acceptance results (`results/a1_wd_only_checks.json`,
`results/a2_acceptance.json`, `results/a4_acceptance.json`), the outputs of the assumption audit (`audit/`), the code and
the result records of the re-run of the assumption audit after the main queue (`confirm/rerun/`) and of the re-run of
queue positions 154 and 155 (`confirm/rerun_a4/`), the files of the exploratory runs after the freeze
(`results/exploratory/`) and the files of the paper in `paper/v1/` (`data/`, `figures/`, `scripts/`, `tables/`; the TeX
sources and the PDF are not part of this repository) (445 files: 106 not included in this repository, 179 included as
cleaned copies, 160 included unchanged). The content hash of `FREEZE.json` (its field
`sha256`) is `4f88f9dd29b0f1ed91643491715429846ac125b416b282c07d2a5b1caf2b6c1c`. The names of six temporary command scripts and of
two decision records (and of their copies in `phase6/`) are withheld; their values identify them.

The published `results/analysis_core/analysis_confirm.json` and `results/analysis/analysis_confirm.json` are cleaned
copies: local paths, approval notes, role labels and references to internal planning documents in text fields were
edited; numbers and structure are unchanged, and their field `sha256` refers to the original file. The table lists the
SHA-256 of the original files; the published copies have
`5ae0d62d37c812ad12dcd89dc17f130ca932303a1feca69560abe3777a3cf33f` (core analysis, original
`859849244c70fa5ac4ddd8a73ab574ec97cdec33c3de1d5da00da7c6811f09a1`) and
`dde50602b3875efe4428926306039ce53b6c7cb73b21e8562c897841e6699212` (full analysis, original
`d9b3e47598b2ac10745455917ef53251a114a70e5918aed584a53f58f577ae01`).

Per-window `.npz` files are published byte-identical to the files hashed by the analyses; their metadata (`meta_json`)
record the absolute local paths of the evaluation machine and are informational only.
The pretraining logs `results/gap_trajectory/inputs/logs/pretrain_dense_100m_b05.log`, `pretrain_moe_100m_b05.log` and
`pretrain_nestor_100m_b05_local_stub.log` (local data paths shortened to `<workspace>\`) and the configurations
`results/gap_trajectory/inputs/configs/dense_100m_b05_config.json` and `moe_100m_b05_config.json` are cleaned copies: in
`results/gap_trajectory/inputs/MANIFEST.json` their `sha256` is the hash of the published copy and `sha256_original` the
hash of the original, which `gap_trajectory.json` records and the records package contains.

Fifteen files of the code record were changed or added after the freeze through recorded amendments (A-1 to A-4;
`freeze/amendments.jsonl`, 17 records); the table gives their current values. Four code files and their copies in
`phase6/` were changed; the code record of the freeze (`freeze/code_record_at_freeze.json`, referenced by `FREEZE.json`)
lists the first value, the current files have the second:

- `chain6b.ps1` (A-1): `9bd89cc3f18a2138208e6b52cb50b7959f39fbd85dbbb9308676bdca07bf558c` -> `eee8ecffe1f81aa6e0e3394dcc86622a991dcd27ec02c39d7abc168071126f1e`.
- `chain6b_util.py` (A-1): `c424b76debe598407c3c30989a6234ae18371a05ef98965ea6b67054b215eba8` -> `e6f965838baf88ff6eb6bbdd5e835c22620609b982ca417f989c28331a019849`.
- `test_phase6.py` (A-1): `75cbfa8152e5dce6b340c17f340e49b794cf9f4a630aab9a9bc8cf212f8a66ee` -> `9b0ac169b901650d4f5b1430c94a1f3cc59a48c94484110400be9db594e1c072`.
- `weight_controls.py` (A-1, then A-2): `473ff8c58542f7f398431181cf11afb14b0b8bf0f261591a88120f3fdc6b2835` -> `49e9f45b8f252ae887b49f9e309d804df8cc0e439dd859fb7f0c4536272caf6a`.

Seven files were added in `phase6/`: `test_wd_only_r9.py` and `wd_only_check.py` (A-1), `test_wd_only_a2.py` (A-2) and
the decision records `amendment_A1_post_freeze.md` to `amendment_A4_post_freeze.md` (A-1 to A-4).

| File | SHA-256 | In this repository |
|---|---|---|
| `FREEZE.json` | `41861741cb40ad202c23c081429b6e6dd2ea0ab6d282106f37b263e5565bbfdd` | not included |
| (temporary command script 1 at the root, name withheld) | `015e97443a5315d270c702d4fe1c2f3cff6674a4bbf267bee63c9e2a565519e6` | not included |
| (temporary command script 2 at the root, name withheld) | `13eb80fe4c78131a0db66e50fec6f871a1ced178c2b693e29700b34e239667ce` | not included |
| (temporary command script 3 at the root, name withheld) | `1bafba324ce0b0c937189b1986bb4e644ede27beebd6d7bf0e662f48bd0de4f7` | not included |
| (temporary command script 4 at the root, name withheld) | `a5c794e0a3c49d60be628c1c3d789bf4b6bdcf08afdaca594dff0c24391de791` | not included |
| (temporary command script 5 at the root, name withheld) | `e6725b5129c6fee2e85fa5dc67b3471d7301dbee6facfbd2114bd6028d137e6c` | not included |
| (temporary command script 6 at the root, name withheld) | `e95028580fa2f06f1d8f9ba009d747a765d1fc8ccc169041dcc3c14a22c569ac` | not included |
| `.stage6/g0_mock/g0/gate_record.json` | `aacc760c88036da47a26afb2f913eb3b260632f3e6d130af374a8151e29deeb5` | not included |
| `.tmp_permtest.py` | `3961ea3a5aef2e5ad8fc91115863040394db3831de374187dd987bd48d9b99f2` | not included |
| `adapt_extras.py` | `2d4eeb705556d2ea966ab1dee1a2880a52135e4cf6c9498fcd937c5f9b4e94d1` | cleaned copy |
| `analyze_confirm.py` | `0d82526e1e751230e9144ac28ebb4c07b4157ba91192c7fd14453a746d613043` | cleaned copy |
| `analyze_confirm_ext.py` | `92a05a2045839c2a12432edfffcd49186b3984dafdb15d0d6235267b0a7ba26f` | cleaned copy |
| `analyze_stageB.py` | `3bbe60ef079edf6d8269cc9f213ea4f40ac4c2b4c6bcee0204c41eee35ef3b72` | unchanged |
| `assumption_audit.py` | `39adede34e6922f0d5f2afeff2dc4437d9a92602d26b4f764d8126e1c97de6d8` | cleaned copy |
| `audit/moe_b1/audit_realized.json` | `81427d14dae97296bb7a36fd49ce1df44066257114702c71e0964db000f51020` | cleaned copy |
| `audit/moe_b1/audit_realized_groups.json` | `f1fb1f22b24ddd7ac63199bcea19832b119a45a2a607b8da42321e3064af2ba8` | cleaned copy |
| `audit/moe_b1/audit_realized_windows.npz` | `5d3f25028a7be2bd0cb5de3bfe294523754ee8309f2465708c3bc04fa0e38f2f` | unchanged |
| `audit/moe_b2/audit_realized.json` | `ee35e396a0f77352a070d180c46293664f99f846512538ca98611ff6ef484831` | cleaned copy |
| `audit/moe_b2/audit_realized_groups.json` | `b2dc8371bc12110d828f6b91cc0b9c155b8239f2c4a2165b1858ac141a8f6c6d` | cleaned copy |
| `audit/moe_b2/audit_realized_windows.npz` | `c4537ec8551e6807eea1782becf964665a8df44f5ff5d2a6536f36e1db7bf56b` | unchanged |
| `budget_v12.py` | `36568c53f0626f93e3e8549d43c24651116ffbec7aa2996073a6e2d438b5d1f5` | not included |
| `budget_v13.py` | `64d7b082d02bb60f3444c381e90fd87dac1fb7f1edfc0940545385fa782e59e5` | not included |
| `c1de_milp.py` | `68e2284160da721a27694d7e14ba82f39d4137a874e5b55116a07fc8d3f8f140` | cleaned copy |
| `chain4.ps1` | `5228722709eee67a70c408cd861f5399b820bca271d2434727cf9fae2b58ada0` | unchanged |
| `chain5.ps1` | `a410f3df49b97235f9f8908b216a70dd8c9a1507dcb7340b80c1b3d90490830c` | cleaned copy |
| `chain6a.ps1` | `b8baa8cd7b7c2afbeae7e76c58f57910cca1033b5b24e30cb4a0250872c8ecf2` | cleaned copy |
| `chain6b.ps1` | `eee8ecffe1f81aa6e0e3394dcc86622a991dcd27ec02c39d7abc168071126f1e` | cleaned copy (amended after the freeze) |
| `chain6b_util.py` | `e6f965838baf88ff6eb6bbdd5e835c22620609b982ca417f989c28331a019849` | cleaned copy (amended after the freeze) |
| `check_manifest.py` | `91e8601219e20759592831aa439387880ee86b0b96eb149c3f13f2cb344c9037` | unchanged |
| `ckpt_pins.json` | `22b2c495950699def8f733c4485f518c1e5bf139c8643eb484afcf0fd5334f3f` | cleaned copy |
| `compare_g0.py` | `629d95838c9555b0634818c3ebe1ab77206dd3db3de0e7e340529fc887c40f64` | unchanged |
| `compat.py` | `33a34c09b1d75180fb4a877ea0ee8a8ad64d285cce5416bc5b28c18683f81903` | unchanged |
| `confirm/plan_confirm.json` | `cd05a1b6ead35d13ba2521f377e5e3231389baeb20bda7fbac5e4c6c1e147fec` | cleaned copy |
| `confirm/plan_confirm.json.sha256` | `979fd58839562eece5adffb0d4b1f91713b2a4dbda19ba86b8f5c973ebbb31e8` | not included |
| `confirm/post_queue/a1_wd_only_checks.py` | `39624d29f2df7c6515b0c0049b2f04ca47543e7c5006488968b267df8e051283` | unchanged |
| `confirm/post_queue/a2_acceptance.py` | `dd429deb351abfcd202045b6580a9cfe8df47a50fc2af4c6a94626cd0fd37e39` | cleaned copy |
| `confirm/post_queue/analysis_notorch.py` | `91f852ec7cc4feaef898e6ec2a72fc88514b6e383bdc940c544bb21ae19bffe0` | unchanged |
| `confirm/post_queue/README.md` | `1aebf45670a85fb9e0fcfedc26971ccf814136a5eeb3b9e0829daf89d356f77f` | cleaned copy |
| `confirm/post_queue/run_full_analysis.ps1` | `214f842631d340f1a8d4ac4474fcff2a90d60a091b3a68c37c0dc9ba1da0cac4` | cleaned copy |
| `confirm/queue_confirm.json` | `47c95918229a8a2ed3eca4adc49d7d80fc89f2ad1cc4ebad0c2935622000269b` | cleaned copy |
| `confirm/rerun/amendment_A3_post_freeze.md` | `48b8d72a52acaba9d4884a2660d1b2e8e020a395e0daffb3647caf4b68043a12` | not included |
| `confirm/rerun/audit_shim.py` | `01591bff7f7db9306861a661ecaccc98b3ee4b7902463b6d900905f8ed21d0ff` | unchanged |
| `confirm/rerun/cpu_check_audit.py` | `dd99b0a4504cc63dea591a8b08fb601d296e70e62b317fd6a1e30edfdb3fca97` | unchanged |
| `confirm/rerun/queue_confirm_audit_rerun.json` | `37de9fc326e6aaad905399cc88be5eb56ef3d19a6de09cea68ab98018111cba8` | cleaned copy |
| `confirm/rerun/queue_confirm_to_audit_rerun.diff` | `abd661f6fe3193222f47099b642857702273d9d64a3934521b963076515c619e` | unchanged |
| `confirm/rerun/rerun_result.json` | `8c2ca515960e09374a8fc84732d72194457b1ae1e0f5e81a5d0f8ad87bbcb3b4` | unchanged |
| `confirm/rerun/watch_and_rerun.ps1` | `0eade46a2acc7d80914289c0645c1df77f351f5f76a1203b72e318d0db4007d2` | cleaned copy |
| `confirm/rerun_a4/a4_acceptance.py` | `09eb601f8b8a2c95e13a57788b990192574d38bb49d125c5e4cbdb33861fe5a9` | unchanged |
| `confirm/rerun_a4/a4_cpu_check.py` | `c36e584044ae91365970d00cb7dfb10855c2464c2efcf686463bac0def0e2261` | unchanged |
| `confirm/rerun_a4/amendment_A4_post_freeze.md` | `3d7aae95950a3657442016fde45b99f48c161a4e9f20f9b396924df6836cf036` | not included |
| `confirm/rerun_a4/expected_unchanged.json` | `33f22a4d6e7e6029ab812fee773f77b12ff986418989659b9df1f327ea6c1c26` | unchanged |
| `confirm/rerun_a4/queue_confirm_a4_rerun.json` | `4056fa2d56666c2b81170ae7b4d37a9e657a8462d441b6864f925c61ea2934a1` | cleaned copy |
| `confirm/rerun_a4/queue_confirm_to_a4_rerun.diff` | `8ea5d926bddfa0cdc5a072f86b01c0c12c0cfda2fb7a6891a75410d497cfe012` | unchanged |
| `confirm/rerun_a4/rerun_a4_result.json` | `c66a563e528ed062d70c70a21f5d09fc4ec21588c7fa6a5a0aff2d4c28dc5673` | unchanged |
| `confirm/rerun_a4/watch_and_rerun_a4.ps1` | `cbf0769ccb27a04494304a7482f5921fbffa52a5bbc49baab56851ba4ab11a1e` | cleaned copy |
| `confirm/specs/c1_moe_b1_books.json` | `68c9f71ff07fa3f0d219b1328fed2b92e147c8ea8600d3112a51221200a617c7` | cleaned copy |
| `confirm/specs/c1_moe_b1_books.json.sha256` | `c204a6b8f1c40d04789665cdb91f402e1aece5b2697bf70d2b3bd594ea01a44f` | not included |
| `confirm/specs/c1_moe_b2_books.json` | `2e0ce3d6b739de4d7be5740e0d73400ef8a983d1d99bff5a8698ea950d6a8b03` | cleaned copy |
| `confirm/specs/c1_moe_b2_books.json.sha256` | `d9b8210a4a157c4aa2505e300c37dd62ea9097e12ef95df3b3ccb79f5f59422c` | not included |
| `confirm/specs/c1_moe_b3_books.json` | `c49bec42bc49210ee0f0ae18354d051d046e01137bc73beb97ea8c7ebbf55908` | cleaned copy |
| `confirm/specs/c1_moe_b3_books.json.sha256` | `14efcf60baabb789f579ad16fd13bab9bb07970ad716b0f6ecd688efeb1a2de6` | not included |
| `confirm/specs/c1de_moe_b1_german.json` | `6834f6702c475f6f52f59615fe0a7c34128e010e5b07144013508745939b1069` | cleaned copy |
| `confirm/specs/c1de_moe_b1_german.json.sha256` | `bbe47d65a277699a59fb8ddb4ad43a5a10f770c82c14612888281bdd43ff9ee5` | not included |
| `confirm/specs/c1de_moe_b2_german.json` | `ded023cc12f885ce77628437295f02924dde47f1653440d04ce5075285ee3c37` | cleaned copy |
| `confirm/specs/c1de_moe_b2_german.json.sha256` | `e5768a59e5fadcca2eea8e1179a0a985046a7a7d8647489c8e9c692e9d658dab` | not included |
| `confirm/specs/c2_moe_b1.json` | `8084928a5fe0432ff8836597f7f29f391bbd4e7565e2dc8235c7670a2db7e9c2` | cleaned copy |
| `confirm/specs/c2_moe_b1.json.sha256` | `a13177d40cc6dd75b130be4753016c81c6851ff3c4141e10bda1d41952389b6e` | not included |
| `confirm/specs/c2_moe_b2.json` | `e16db0833a7317c2e7701d362907653b7b497af1841ca46125c2d017a409dfa9` | cleaned copy |
| `confirm/specs/c2_moe_b2.json.sha256` | `1d229d2a1843209c41e5e2e8f02449d4a6f533478eac548b4b2592e95d80d37d` | not included |
| `confirm_plan.py` | `757a94865ee1b02edfacdf18c209cace3ed0faf2b70c892cdbc1192d4b6d24a6` | cleaned copy |
| `conftest.py` | `93497ae432770eb1374cc081ee554407a69df1aed54c682f7fe94421c093fdef` | unchanged |
| `crossover.py` | `d3fcf6c2ba65fd8bb7f67c45557e234fab587547048fb4feb36625e5b960c1c1` | unchanged |
| `data/data_manifest.json` | `83a3494b8546f5d8bea9c3766fe70c4e673960eeafcef49adbe9ee6f372700c3` | cleaned copy |
| `data/dclm/dclm_cont_heldout.bin` | `7000c98f95bba8b47ec5c06c7ec1a1114811d30eaf939dfe737f5dc757e626d7` | not included (rebuilt from public sources, see data/README.md) |
| `data/dclm/dclm_val.bin` | `0644eac43505ad8f3ba78c8dd8580862e7b69dcbf24080dd3e8082692186ed04` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/algstack_test.bin` | `952a5831acf24269be46cba6d0231fa77173ec7bc2e101520bc42d019397ad85` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/algstack_train.bin` | `24a089e7b56a7571a1e71f773850aece3d89722e6245fbaf5e10b4401866a781` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/fr_test.bin` | `b989c7ed77d53eb67b2f1590b615d673428eacc1cafa88d1cb06d851f8b571ed` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/fr_train.bin` | `0a84d8b65c17372d4e9d4f3b80aa92a6b0951ade069850a520b266f6dad8fb97` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/fw2de_test.bin` | `27e080a102cd6e8a947a3e157ae0d3a357e0489d916f5c117231d03439b11877` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/fw2de_train.bin` | `c0ce16fba68ae066bdedd4e0a46f3e2ad29f5e6cc08904cd6f63d9273378450a` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/owm_test.bin` | `77cc6d9fd78c434bb380aebd461dffe6a9f2e710cbd6b600249f8c6675011d92` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/owm_train.bin` | `3a6bb73e1a3d43f9910e49455e325b76118ac436e31089301b63956c14138d27` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/pg19_test.bin` | `3ad95cf1304d1a2482333635efcb36d01aff6c9d31a4342ccab0ee75bd6b05d0` | not included (rebuilt from public sources, see data/README.md) |
| `data/domain/pg19_train.bin` | `24ec92cb6dea867c575898eafafe8f2ab83aed96f3f6411d77a3badbcbed036f` | not included (rebuilt from public sources, see data/README.md) |
| `data/streams/pycode_eval.bin` | `08926d4af5b2d387d27aeee161b178df058a2a0e1cd9c3ca50194fda0cfb2a88` | not included (rebuilt from public sources, see data/README.md) |
| `decisions_v13_points.md` | `c2442c069622e852d78c685b8250b48acc87b0470eeb1d896662e44299e2e27b` | not included |
| (decision record, part 2, name withheld) | `3d9d34b5a361a0fb931a3e7673e757766e242ae3482e420faab821d028aa1840` | not included |
| (decision record, part 3, name withheld) | `779f5143cead4ed7fa7c442081f475f06c44fe01a089ba00767e82995f262829` | not included |
| `dedup_check.py` | `e815668b1e61bb21aca77e1986a04a482ca5c183031f1a4321a90a84e82af489` | cleaned copy |
| `dl_dclm.py` | `db7a2522254b5f655cf5e1ea04d7c00ff918edaf7a25ff9af0770431afa3a1c4` | unchanged |
| `dl_dclm2.py` | `246fe2c8a9b6b1e5616d09bc953b69b580049f82b637d7d640af129c6a84e70f` | unchanged |
| `dose_draws.py` | `bbb3c5c03dfb9cdf80f7e08740eabc7554a1fbbcbdc4525f101b34f20562aaa2` | cleaned copy |
| `env_check.ps1` | `a0834bf74a44975f08c1e97cbf0cb74972683a37029e6aa23c6a46c2fccb46c3` | cleaned copy |
| `eval_ckpt.py` | `6a610c2a69fc0b1cf311bcba5640b6e3412537c77d75d284e89869d28045beae` | unchanged |
| `eval_windows.py` | `0f909d1e23c2e1bd3ec3765778ddf927ad2e3ccc036a6c1eadce8e822f2ecb41` | cleaned copy |
| `forecast_io.py` | `c5a461aa038e72a827d215e6f91c854b5f2d30641e9816fa49c4bfb3d60c2983` | unchanged |
| `forecast_probe.py` | `3e1cf5b78c382f9239b7e0e75dae3ceda4b81b415f7631cc679aca958d47a38e` | unchanged |
| `forecasts.py` | `035672940515d8590163166210e3e7c51d098e479ad898c097d9bed9ceac738f` | cleaned copy |
| `freeze/amendments.jsonl` | `b69bb2f478d585cb19e121e05dd15acb6f38123445fd3f70951d436a1782872c` | not included |
| `freeze/code_record_at_freeze.json` | `a32c85b6adad397ee19fa71d50e527d7a7c04485f6e34063e6f52f2d25d5238c` | not included |
| `freeze/code_record_at_freeze.json.sha256` | `2ef560dad284e8f21f6c390546c25f9dbd688f591b4587882bbfd492ed2bc040` | not included |
| `freeze/forecasts_v13.csv` | `4f8677e969e005560da9feeb542194b057d45734135b49c5079eddd77b56025a` | not included |
| `freeze/forecasts_v13_meta.json` | `08e6c08b5ce762ad2c5ff7831e57c25d27de7603b1db6ac96f9ab7c1a9ea8dee` | not included |
| `freeze/freeze_record.json` | `41861741cb40ad202c23c081429b6e6dd2ea0ab6d282106f37b263e5565bbfdd` | not included |
| `freeze/freeze_record.json.sha256` | `b9cb87147bde2dc6c80d35b9d334c5c7e24a1e27d00e66880c4c8da5a4d3c8da` | not included |
| `g0/g0_gate_config.json` | `feb8418887353c4734b6fa0c30a691c3fda8f6707310c553640e2d971f99312d` | cleaned copy |
| `g0/g0_gate_config_b3.json` | `eff3bffd1b3962bcb3b44fd266246ba2806bb39a2c45a10577179ba9ea36c6ee` | cleaned copy |
| `g0/gate_record.json` | `bdf3d79c773bcf7ed417b12768ca940e56b2b1b110d4121c0e777e2bc4202ff7` | not included |
| `g0/gate_record_b3.json` | `fb9ae3679e441085fdf2df9e2b302bb5183daafc2734322f75f01b497638483f` | not included |
| `g0/gate_record_registered.json` | `9259ddd619332de2a6ce72e6ba18458a36dcfa86cd81ff9a6965a4a46d978518` | not included |
| `g0/moe_b1/margin__manifest.json` | `845400eb3cf999e0bfb6b8e8007c4b0cc40d6ad904bf3baa03517bccf6803282` | cleaned copy |
| `g0/moe_b1/margin__manifest.json.sha256` | `6f8b3d81ba622262d07dfb072706657f08628d36c11fca53ca6d8ef7ea8fe03e` | not included |
| `g0/moe_b1/margin__probe.json` | `f31e0dac42a9958962357d6898631ec5994a8ecf1de9fade723ee58940be4be4` | cleaned copy |
| `g0/moe_b2/margin__manifest.json` | `38a6fcbf810fc97a127a5629d2132c9c20301c61cb440cfbb94cfdef02dd5ff4` | cleaned copy |
| `g0/moe_b2/margin__manifest.json.sha256` | `c5bdf48b182637b1ac83c5c51c991c32d82edfabd262b3127d79a57a94c4b04b` | not included |
| `g0/moe_b2/margin__probe.json` | `ef5c22db1da71fb43490427807d6f6f911af6973515abb7760c0aec7294fbe69` | cleaned copy |
| `g0/moe_b3/margin__manifest.json` | `597cc9ea76010d92bcfb28eb1f7f7de22992e87aab342b47f87b7e91d2e190e8` | cleaned copy |
| `g0/moe_b3/margin__manifest.json.sha256` | `9080187b4704dddf4f6e3e40c427cb603900f55871656c48ff77801609296dcb` | not included |
| `g0/moe_b3/margin__probe.json` | `6803171fc905d2e4f89166b963d5251665e7b83a3adf1f37291aa0f61817d1a4` | cleaned copy |
| `g0_b3.ps1` | `ccf11b15429d8ccfde9845256278ebc1d9695b0fb980165ad4efd9d17a5bcabe` | cleaned copy |
| `g0_code_freeze.json` | `ccddc6e14ee613b6ce2107a459c13eb7681a1a488a7dcdb80b75756e67ec9115` | not included |
| `g0_gate.py` | `bea5981dc3e3e75a3e65f65a221b936bc9fdf830ae25f660d6d099889ec1332f` | cleaned copy |
| `g0_gate_config.json` | `feb8418887353c4734b6fa0c30a691c3fda8f6707310c553640e2d971f99312d` | cleaned copy |
| `g0_margin.py` | `b92f9e83cc3153f25b712db4ba6a9b3d6d4fff7040abb543a3eba0b8e590f144` | cleaned copy |
| `g0_moe_b1.json` | `ae189504bf39de0497f4986d2f0c163794ab876490a2562a7a34562d58e9bd66` | cleaned copy |
| `g0_moe_b2.json` | `8d9dd1d91dc5d50a1060356e293cc980e53c747dd13786bf08a7a1b843f50c56` | cleaned copy |
| `g0_moe_b3.json` | `25d1bfdff02e919ff3532fa6b1b78bfcdd22c929328a1aea3650ffcb8e9c69f5` | cleaned copy |
| `g0_nestor.json` | `4d6994fbb1440668a36314982c921efd8e89924f896e08a16c72ca57c3a0b5ba` | cleaned copy |
| `g0_probe.py` | `966403f8ce6cfb5e4a04bb9bf7c7a85a2cb37ea8577a627f498230af4a25f3fe` | cleaned copy |
| `g0_probe_v2_orig.py` | `db99a6db2371ca40123655ed4eea797cbea012e4dabb705928bd81fd522a2f95` | cleaned copy |
| `g0_rerun_compare.py` | `24c5c08fd42e9b7b0f3e1579b973fdb6aa28e3c77fbc1b92af4963044f80a231` | cleaned copy |
| `g1/g1_gate_config.json` | `ace7a63dce0850ad6c9a199854dc9fbd17c08c97111631f72f1d05237844cb23` | unchanged |
| `g1/gate_record_G1.json` | `9a2a82ed168924fff7be139c2ae6113d9e274a6abee7f81152d12b99db7a41c1` | not included |
| `g1/gate_record_G1.json.sha256` | `dcf66901e4601fc7989125f4ea21950fff766af47e79086563802a89b355c06e` | not included |
| `g1/plan_g1.json.sha256` | `85a6f6aea2d0f8e5af051fd0af76d5ddc5fe7c29e3916c02fe06c2d27278dd85` | not included |
| `g1/specs/aa_moe_books_a2.json` | `1056912c7c45cbe22de9de8ad77ec50eda96b7bd7d3ef18c4411fb02ba6e3520` | unchanged |
| `g1/specs/aa_moe_german_a1.json` | `0ada75fd50c0cf007978f37bffdc3b8c7a27f0f6fface40673d55a00dd8818cc` | unchanged |
| `g1/specs/aa_priv_books_a1.json` | `449bc61af5f7f0c5220a25fc0273dc58ad1d1f7f172bedfe1973c3d6da8f29be` | unchanged |
| `g1_gate.py` | `63b4ec7a9e1742846847d1bcccd5a2283aa9f7eadcf782a1394a8056e25986e7` | cleaned copy |
| `g1_gate_record_MOCK.json` | `4cb2b27cad339165a5ced3e1b7bdc300b281c879b2866eee1daf86f8d7649b11` | not included |
| `g1g2_config.json` | `298b74d9da035f12f275ae008044c4d8a11a4de55760c82da5758dd826280520` | cleaned copy |
| `g1g2_config_MOCK.json` | `a53b8511cea95c97ae300367f960202ff8d3f71d6268a4f690eb93cba384c750` | not included |
| `g1g2_plan.py` | `de361c6406f2d711214ce4cfe60ba60a2be30806fab48e44a480cd36562c1339` | cleaned copy |
| `g1g2_spec.json` | `cf6ba4ea342b7aae5468736cedf531b0cb8d6aea4dadb7166f604e2485ce29dd` | not included |
| `g1g2_spec_check.py` | `0b5cb5ee8eda6ab60f00bcb821effd378b289590b75220628283864bfcabf9af` | unchanged |
| `g2/g2_gate_config.json` | `bf45bb48aeda69a68a47641a8730bf189b330e8c71f92158a7a70632b9562c08` | unchanged |
| `g2/gate_record_G2.json` | `2c526ae8989ff2a4614b839993d95f3359e58edb102a3812f8990498b6b9f854` | not included |
| `g2/gate_record_G2.json.sha256` | `165f4935cf5330a7bb0f7f492cb31382212f3238ae9644b9064c91758b7beab8` | not included |
| `g2/plan_g2.json.sha256` | `f34064976e0d1d9ab55523038a51d6bc3931f76c610c9e02d9cb0b65c8517583` | not included |
| `g2_gate.py` | `16a8709ea6bae9dda11ac1646d492db739465ed8cce45eb79d921a8d0b58c825` | unchanged |
| `g2_gate_record_MOCK.json` | `179f68f98cdd0b8d5a17a136e0ef983a09684fd88c71347595ce99cc0c8ebae8` | not included |
| `gate_common.py` | `b83872ebd1093287f946d432f9357057d41d8ce03459065cc3d59b91b433a8c3` | cleaned copy |
| `gate_rules_v13.py` | `654c5ff8883644d0d5d4e0f90b46c8ae5bbd4d9d086473225e00be0a5fa4e23c` | cleaned copy |
| `grad_snr.py` | `93d09556f5ce3b9b36dc3fd06fe813d6c883d91c96f9539d0c1b5963ac2c9cb5` | cleaned copy |
| `hooks/after_G0.ps1` | `831bafe5641433d6101cf3038e378d86018ec54480716fbb4bb2cb5400bc7585` | cleaned copy |
| `hooks_after_B.ps1` | `8ec1a2a860ecdc5232111cc9002ddfee96ad50935065407e3db58740c1d69540` | cleaned copy |
| `hooks_after_G0.ps1` | `a1497f6890cd2575a3b64fecc214c4494089df4608577ee0c4fa77fc04ef0f3b` | cleaned copy |
| `inputs_v13/entanglement.py` | `32305dd63c3bded9c1534606b70fe46bba5bf9d784c073d9fb6755e051899d71` | unchanged |
| `logs/chain6b_code_sha256.20261113_174045.json` | `b310827d385543b05b787bb9cf894b54e2622f6bf6f6e2e6a0242da77b9b7fe2` | not included |
| `logs/chain6b_code_sha256.20261115_015342.json` | `72b5d6b10192ad2b5dc1d05b65b84f2ea214a26ddbd574ad97774206fd8df389` | not included |
| `logs/chain6b_code_sha256.20261115_015647.json` | `ae5e83a5310e1321548f5b62c79d36b8a11e6d19df3fa6b55b5b1ce5ab4df582` | not included |
| `logs/chain6b_code_sha256.20261115_055334.json` | `36c013585c69b5ddb2bb1258694667d3e08bad8a78a80ac5b38ef3226e920256` | not included |
| `logs/chain6b_code_sha256.20261115_093520.json` | `09fadd3296aa90adc2925a70581337204cc9f883a52e6c4a1de5010676a66134` | not included |
| `logs/chain6b_code_sha256.20261115_143708.json` | `a32c85b6adad397ee19fa71d50e527d7a7c04485f6e34063e6f52f2d25d5238c` | not included |
| `logs/chain6b_code_sha256.20261116_135826.json` | `6c66fed7bdd9281fe1bbf9d5d4d89b4783e2d948cd0660785b370940a3691a84` | not included |
| `logs/chain6b_code_sha256.20261120_060513.json` | `19f1a94782ce50fca3f998f395a17eda6edc821669e822f1e640b07773685d8b` | not included |
| `logs/chain6b_code_sha256.20261120_130432.json` | `96e17138de228c22b75d4e8042c89924d315aafeaf04767b8fb59d9bd3dfa261` | not included |
| `logs/chain6b_code_sha256.json` | `ceeff62c813286dba75ca6fe04fca198e2f58c633513e6a989927514a665540c` | not included |
| `logs/env/conda_list_explicit.txt` | `8dae04d2ebe554175bae1e088db19684d749ab03463d122982e694df3aa6d587` | cleaned copy |
| `logs/env/pip_freeze.txt` | `6013ccfea029be866b4dfe250a7a6d88aea91cb02550784d9d680215a3fee72d` | cleaned copy |
| `memguard.py` | `3f0ba60f4ca944067e5acb8a300b702e6f3cefd37307db35ab253d54e0cdc098` | cleaned copy |
| `mock_chain6b.py` | `798d359b9940b6311ecfaaff52dcf1e5200035db54c497f1933a74a0906adaf2` | cleaned copy |
| `mock_confirm.py` | `b16a1f7f09fe2cdce3cfcd42070a783b59cfb1ae7c15d448682040e41df7da51` | cleaned copy |
| `mock_g0.py` | `caa90e4481e6b06879d6bd40044cd79fe4fb95bf08499d2c4f2aef51855990ad` | cleaned copy |
| `mock_g1g2.py` | `ad2eede870e5b5c43fe7cf8058fff121fe7a785e85e8906283434105f0955b33` | unchanged |
| `msvc_env.ps1` | `b68f63129d2a46ab36daf6e471896a3f7f5b39d7a2375429d406fe32a72ea595` | unchanged |
| `nestor_books_feasibility.py` | `8739b64cdfc744a17920e077988c8c867a8551685f949e06941cc3f7b482fefa` | cleaned copy |
| `paper/v1/data/bounds_check.json` | `74993fe3424eff3749f42015167ac6b47ad526dd6f597f866c69be079cd0ba41` | unchanged |
| `paper/v1/data/c1_results.json` | `8deb6b7eb39449c4a312f74045fd55df0d12dc06ecb97ecf13c74b1ddf216881` | unchanged |
| `paper/v1/data/c2_results.json` | `3eef8e34fea0936cc00810f065f501685efdc7da02179aa4e415e528e9bbba66` | unchanged |
| `paper/v1/data/claims_ledger.json` | `ec2f27433d3983ccee457291f6e2adc7e672390b32f47d3c404c0a1365f4a3ab` | cleaned copy |
| `paper/v1/data/edge_overlap_I2.json` | `ede74fb4b93fdb4ec805714577ce5c521d0d5565ab77c540be009a8758cc2e95` | unchanged |
| `paper/v1/data/edge_pre_freeze.json` | `3e49016b992a7ab9b74017a35f1c23b37965665e82f1761db5e131c444305d29` | unchanged |
| `paper/v1/data/edge_refs_check.json` | `759cbeee2daaa5ab7e7a156d6b556edd9338b88ce670d90b38ff1a0496a91d41` | unchanged |
| `paper/v1/data/entanglement_results.json` | `e31e49df650e86e0bfceda02666103be18c7da615abba3119b3b30d9db16909d` | unchanged |
| `paper/v1/data/exp5b_facts.json` | `64525afa6a9b36c8895536c0ed8eb53c2559853509db26f3c728387d91cc8c81` | cleaned copy |
| `paper/v1/data/exp5b_values.json` | `894516176b294b949b4dda3f853235d93f590f657dac2a172918d6f37c8ded50` | unchanged |
| `paper/v1/data/exploratory_values.json` | `e8e64566a807b86a5c567d038100a74d7bc52736195146ab12e7e00238f48129` | unchanged |
| `paper/v1/data/fig_arch_facts.json` | `59715ce652616918e6a7ec799a6940890b1898b0aad4405c32c84b49f79828b0` | unchanged |
| `paper/v1/data/fig_edge_values.json` | `ad11c9ad6092e45c16ac2b587652ec33137f3eaf6bf62483387ee3414c5bf761` | unchanged |
| `paper/v1/data/fig_repro_values.json` | `8bbcd0b0b5804888b8f6566676ffe0192ec1ef88eb44ae2645414e88d58c0a69` | unchanged |
| `paper/v1/data/full_results.json` | `74becacae10ffcab9722cec46818b95d83d0e2a2adedab313526a35af77948cb` | cleaned copy |
| `paper/v1/data/g0_rerun_compare.json` | `d953cce7c2ed283311404331080ac083a28140cf82e821c489b6c785667fa922` | unchanged |
| `paper/v1/data/gap_trajectory.json` | `df6214fc3b1171ee1d15510b890d3434660f04076d7c50d283750cd6e33e2ee5` | unchanged |
| `paper/v1/data/gate_record_b3.json` | `d47e98e550c7c09d4ce6d2365a6ae88c904370580839cefd55d7b79880e8209a` | not included |
| `paper/v1/data/gate_record_G0.json` | `375395aa767b5daf8248b4f2a0592073bf4ec7958f0ef7a26e8d4a72a3895197` | not included |
| `paper/v1/data/gate_record_G1.json` | `c707202ee35b685f9440cdb3fe13ec6f127b7ea7abcb84729d3e530e3a49ae71` | not included |
| `paper/v1/data/gate_record_G2.json` | `1d7e76a5421b93f6c18ee7306be65432ef7001e3eb7ca5a7bbbb894194bf6848` | not included |
| `paper/v1/data/hardware_local.json` | `0c12b9b13e8386b0159d07b6fcabbb41a7100b19f23f2df32395d4aa9fa5a88d` | unchanged |
| `paper/v1/data/hours_outside_state.json` | `b38d73befd5b132346cdd19b07fd3bc2cbfe3ee39e5f396768c8e81a4404432e` | unchanged |
| `paper/v1/data/mi300x_extension_data.json` | `08c412ce7facd37f0b70cc5519c64a3994503b00491eb08ce60ef8efae5cd5fb` | cleaned copy |
| `paper/v1/data/nestor_books_feasibility.json` | `4ea49bb82b27dc1fc633ce71b0b93abf6f49155850301c4202989ae938ecf9f4` | not included |
| `paper/v1/data/palette.json` | `1158c69c63024aaa4e935039721f58331ed0c5ed6e4c637de54834c4f9b84d4d` | unchanged |
| `paper/v1/data/provenance_b15s44.json` | `b1b7f0ebaa434f28b45eff9db873a2584258e91bf17b65cbb3493abb5413707c` | cleaned copy |
| `paper/v1/data/ref_verification.json` | `479f1d199d41f356a451468de7c3cfe81b3968071525145cac225bad6213616d` | unchanged |
| `paper/v1/data/reproduction_stageA.json` | `e50d9126dd20fc329caaedabb9033048d93127aa75247cb13812086916d9749b` | unchanged |
| `paper/v1/data/stageB5b_continual.jsonl` | `43a64f66bd4cc9c423ff91f434aafa7f12200e111e077b0e4fc6d324f5f23ab1` | cleaned copy |
| `paper/v1/data/stageB_window_ci.json` | `9ddefbbf58742d67f12f9a4af00a74033237eb7ff2819e15f4dc21acdd13e225` | cleaned copy |
| `paper/v1/data/stageC_results.json` | `dbac1777b03d866c036dac10449841082f045bbd1cd9aa7c5edcb262c5794185` | unchanged |
| `paper/v1/data/supplementary_values.json` | `c3aba22c748f0f7b93dfab2a8c4e19cfb1f184c5efc4d35414f9a7b32728ca0c` | unchanged |
| `paper/v1/figures/caption_drafts.md` | `49268a224a3485adf1098ed7904ee1d9dac099a329551c25ae18822911a32ad9` | cleaned copy |
| `paper/v1/figures/fig_arch.pdf` | `f83fcd96c3d83075b89ee83240995df08ba29587d7ddfba3d8a741d2d2d90040` | unchanged |
| `paper/v1/figures/fig_arch.png` | `a93b3b296f7b336eb2c5a3a7688de03f8f21dc20725932902c5aa2e84ea62cc5` | unchanged |
| `paper/v1/figures/fig_arch_facts.json` | `59715ce652616918e6a7ec799a6940890b1898b0aad4405c32c84b49f79828b0` | unchanged |
| `paper/v1/figures/fig_c3_layers.pdf` | `b6ea8f45b821f7860a9ce4fdd5035c5ba132046559bc61123f6f7120cc8dcbac` | unchanged |
| `paper/v1/figures/fig_c3_layers.png` | `5b06a9802a3b9f583c6405a36e84c3790250399a034d0f1522e94a3a59ec5980` | unchanged |
| `paper/v1/figures/fig_c4_windows.pdf` | `ba9d8ace2c14cf0d62afaee55f304d11b93cf8eb57d12d409ee279c09d42d3ff` | unchanged |
| `paper/v1/figures/fig_c4_windows.png` | `25bd53b7c6a61b787cc5885eb07676b679379095c9340a66abc2e9cb7465275f` | unchanged |
| `paper/v1/figures/fig_crossover.pdf` | `19375f7898c299c7ae44b349ab5439641a7b37909c1117b6a6d9f9499c298ecd` | unchanged |
| `paper/v1/figures/fig_crossover.png` | `f9ffd1b96b13155df0d30d68cb9575767de1985e79850c60da2e479b9cee33ac` | unchanged |
| `paper/v1/figures/fig_design.pdf` | `d26bb2cc54c202a3b95d0e1303273f80c2aa807002d6040e0be3ba427e0578fa` | unchanged |
| `paper/v1/figures/fig_design.png` | `d3a9a7156bccde5eb420cd301ede68a57cbb6c3327c4fdc52615d1bf579f91cb` | unchanged |
| `paper/v1/figures/fig_edge.pdf` | `f36f0bccb5454ea97400a11419361d1ecbd0a0bb99e81479f605836e9e534310` | unchanged |
| `paper/v1/figures/fig_edge.png` | `99fc02b6f107d44b6c3f384ef4d055c85c6ed4e18b7e7794b56964045263e2d6` | unchanged |
| `paper/v1/figures/fig_edge_values.json` | `ad11c9ad6092e45c16ac2b587652ec33137f3eaf6bf62483387ee3414c5bf761` | unchanged |
| `paper/v1/figures/fig_entanglement.pdf` | `16a7aa36a4534aeff79f912ee704976932a8a2923e1412c881c415bd628c8ae6` | unchanged |
| `paper/v1/figures/fig_entanglement.png` | `ed1341379e97a1ff33ba0a36d2236ef21a80f614727d2e6852dbe04adbebae18` | unchanged |
| `paper/v1/figures/fig_exp5b_budget.pdf` | `ea594ca0055ce2dfb61a775f167d6f368f944cd3f03131ad0eafc73f50cd5f11` | unchanged |
| `paper/v1/figures/fig_exp5b_budget.png` | `d514093b09d1f041ee9fec0b10228c1c502da95d3d5432bd18164de29e6872ea` | unchanged |
| `paper/v1/figures/fig_exp5b_traj.pdf` | `8ce2682b87e8510d458f2b16185d4091b7a82c88b44b8e32a80576c870cf63fa` | unchanged |
| `paper/v1/figures/fig_exp5b_traj.png` | `dade21414a21d4257a8b748b89a9a82cb9af7968f95e63cc0338ba7de3adfb1b` | unchanged |
| `paper/v1/figures/fig_gap.pdf` | `c54a23374b1852deee0ffcc7506cf799ca9e7fc2669f83e171bcaddc7c0a38df` | unchanged |
| `paper/v1/figures/fig_gap.png` | `7b0004b80645f1fa6b4571e3adaa06f7f443bd50dace5143b40a7638b3f12266` | unchanged |
| `paper/v1/figures/fig_repro.pdf` | `5318ac3cd0aac78e7b0e2f1b1c9da9b51a124da371a20c265712f9d8670f0d11` | unchanged |
| `paper/v1/figures/fig_repro.png` | `e9377793f6b954abf6cd2ccf519d0170a8f4bb0d506b30413c9f98108a14479c` | unchanged |
| `paper/v1/figures/fig_repro_values.json` | `8bbcd0b0b5804888b8f6566676ffe0192ec1ef88eb44ae2645414e88d58c0a69` | unchanged |
| `paper/v1/scripts/author_slot_variants.json` | `d6d67e93abfaefde3d5334161377bab28365f8023506693bbfcd300d61463351` | cleaned copy |
| `paper/v1/scripts/bounds_scan.py` | `886a2c49f4fdc8aba1ccad76e8f6bcf12de4f4cdf93740ad11784f8e62b8e3cc` | unchanged |
| `paper/v1/scripts/build_ledger.py` | `8948fb4ad84cc7bcf8f6b3799313ab0beeed770b17bb72407d202e75886fbd19` | unchanged |
| `paper/v1/scripts/check_paper.py` | `b7292c77dc6359d9d25af85a6dbef30be2055fb6d85f32d26a30046f209883fe` | unchanged |
| `paper/v1/scripts/fig_arch.py` | `ca50a18140ca6cdf3965137d8b0168e89501fe08ab133a0cad51e0e72f35dd71` | unchanged |
| `paper/v1/scripts/fig_arch_facts.py` | `17bc8d6dacf8c1751653f61989b7f0627068b1b0337db437f03ad5b7ab71c4d7` | cleaned copy |
| `paper/v1/scripts/fig_c3_single_layer.py` | `baa800788cc0012631be022660aef224dd134a3ce9343494b3c60cbd0b28095a` | cleaned copy |
| `paper/v1/scripts/fig_c4_per_window.py` | `e5043c19f4023ff86b92f17f555ddbd95000e149aca627ebbec46a8c0d989e36` | cleaned copy |
| `paper/v1/scripts/fig_captions.py` | `ddb197c272cf1598586b233e62b369d1153a3591c281bcb15d2f38ddd15140f9` | cleaned copy |
| `paper/v1/scripts/fig_crossover.py` | `b00a0ecd7826dc23efd1386eee0d8885e879eced877d8006331e7ea27b5cdd96` | unchanged |
| `paper/v1/scripts/fig_design.py` | `fb83c5f6aef0ebed3db8d62b78e8a93a584b45d926d3f516c32804c41f4bc5d9` | unchanged |
| `paper/v1/scripts/fig_edge.py` | `3fca47dc4498995fa27ddf057e58366206ae30d014ae054de88e7ed5a0defe09` | unchanged |
| `paper/v1/scripts/fig_edge_extract.py` | `7e485c515c69e3bb5f005f89eea1678ae992cc30d0546c7fc2152c6826d38d90` | cleaned copy |
| `paper/v1/scripts/fig_entanglement.py` | `fae1d6c61a912a8b89d0dfeb8ab638ce49dd9b6246f663e1f02a158f985898e7` | unchanged |
| `paper/v1/scripts/fig_exp5b.py` | `5f45a6ec118675d980e6c08cf674e7ccfff055283b7af832005b477968a554f5` | unchanged |
| `paper/v1/scripts/fig_gap.py` | `824c91f3c6aee25946d711acf3f92cc7eca728c670d2570df621ad72df0158eb` | unchanged |
| `paper/v1/scripts/fig_repro.py` | `5c12aec6b2f16ba4e44f3d6e58a47489e149629dad0b14c31e372fbb3c8ac41e` | unchanged |
| `paper/v1/scripts/fig_repro_ci.py` | `06eeae13d31eded98c484201048d879c49c0cc8c804647f9e1708e6f3472a249` | cleaned copy |
| `paper/v1/scripts/figalign.py` | `8a618e1b8baa0cc33eac8d3a60b7affdbccf480c41706c1790d817c7c11c9e2a` | unchanged |
| `paper/v1/scripts/figcheck.py` | `b4bd3dff2e07aacc6b0bab5ae9d0b6d3a41a15f48d2e0036760980b55c6c459c` | unchanged |
| `paper/v1/scripts/figstyle.py` | `67759f4de93a69f3c5ddfcf7af16ce248983e9b773d4063f908c2f3c97c78076` | unchanged |
| `paper/v1/scripts/fill_author.py` | `8ab438f7ea18c1060b4066ce956df2c07888f37d056c4d9ea7502c07df998d33` | cleaned copy |
| `paper/v1/scripts/fill_core.py` | `5d5c75d36ddaa6eaf7e6d8928bc16fee32ed5584f1d3af32f6a0ef917cb56179` | cleaned copy |
| `paper/v1/scripts/fill_exp.py` | `b94451aefb4eb7b8fccc037951882bcbc0211c09706879a7de540d30dea47128` | cleaned copy |
| `paper/v1/scripts/fill_full.py` | `36e82f0755847b244a523ff27f5526831a43272e1da92aabf4441655b8a8a5d5` | cleaned copy |
| `paper/v1/scripts/final_texts_core.json` | `22d1f4b8533712a5a4618a0ca2ae3f093d4febeae5b1201406c76215d368776f` | cleaned copy |
| `paper/v1/scripts/ledger_manual.json` | `af545f2bed73d834348e295b4f7b3041d07c139162be87d8f0c1148199b2659d` | cleaned copy |
| `paper/v1/scripts/ledger_sources.json` | `4a23c0b4b81b8f370d95f9a7998b3fbfdc8a72ca45448cccfca2c6f8461eae10` | cleaned copy |
| `paper/v1/scripts/make_exploratory_values.py` | `443059be125a9b01bf108b465f479663c2f6843900b8fc193aaaf4a7de8b1179` | cleaned copy |
| `paper/v1/scripts/make_supplementary_values.py` | `b689d3642eb4c88dca891b7f67d994632930a82e9500288bd5ea069aa95072b5` | cleaned copy |
| `paper/v1/scripts/make_tables.py` | `c372529cfa4e86a9b443c565c417f1e6939624d316b95a8d0ceecee12fdabf48` | unchanged |
| `paper/v1/scripts/placeholders_exp.json` | `c679588c7d20c7950ac18fc0d0be9f44e2420a0553e835d95c21962887d45f49` | unchanged |
| `paper/v1/scripts/placeholders_full.json` | `34fb4191bdb6ea1465cfb4ff9a59c42ea3fc81fbcae54ef8986f556309321319` | cleaned copy |
| `paper/v1/scripts/write_ledger_md.py` | `237f0b3a7ec3d313baaac99894591b5f8ef5d6414c95732f401d4103f032187c` | cleaned copy |
| `paper/v1/tables/block_status.tex` | `afd6a8b18eef0d91a12e65e77eb213d77bc3e6b6c941f1bfa3d4b364e91e698d` | unchanged |
| `paper/v1/tables/budget_final.tex` | `5ad87be3802bcbfc6cb970324392f5632fa1b1e65d72a68a48c07e8fb4ef7303` | unchanged |
| `paper/v1/tables/core_draws.tex` | `8ce436247dace232fc31472fdc2759910a274a26cb61325dc1dad431ef7961ec` | unchanged |
| `paper/v1/tables/core_e1.tex` | `8eb0a92a9083546904a651c4e623a8f0f32d3643143a41462705d32d5fc09c59` | unchanged |
| `paper/v1/tables/core_variants.tex` | `2e5b5a4b9407d58c10bb3cb4a72d6f5eeafd95de01a9dd0a2b67b2431ca69ef5` | unchanged |
| `paper/v1/tables/edgepre.tex` | `0cc77994c09eac26112ed1580c9fe42f55244c471a799fc397a6df41205b5932` | unchanged |
| `paper/v1/tables/entanglement_full.tex` | `4d48906706327ebbcc047d5784e19fbb2cccd6a802d8b64266be159d54c86365` | unchanged |
| `paper/v1/tables/exp5b_ctx.tex` | `8e08a53548a2fb50254c0a2df8747915de0dcfaa8bcced2348fdddb794c44045` | unchanged |
| `paper/v1/tables/exp5b_heldout.tex` | `1e7620c3ea998b6675089845391d091957b20d8d735d531815f8efe697f67874` | unchanged |
| `paper/v1/tables/exp5b_stageB.tex` | `bb0acbd5e044ad73fffc6ff2546193dd2263f4500cb9f44b94e34fe89c183bb0` | unchanged |
| `paper/v1/tables/full_audit.tex` | `bbdc647293e098a8d0e8f1b0651e2a50fafb8d2746d23612fd5a4ff9cd174024` | unchanged |
| `paper/v1/tables/full_budget.tex` | `d9ec249e372a838d96ad03e5d4c660a2e01255952f560a95702c7c975e280d2e` | unchanged |
| `paper/v1/tables/full_c3.tex` | `16d7e366ae9823a4f3de8dca37ddf7ade0aefa0f26624c1b19871103d109c6f3` | unchanged |
| `paper/v1/tables/full_c3layer.tex` | `0d76bcb1c124dec5225f56d0957725a9ece02d19ba0971abe9cac75a33813a30` | unchanged |
| `paper/v1/tables/full_dose.tex` | `99594a090739ee7bce0b84415dde13a3ce1524f7287b55c67e5202422bebda0d` | unchanged |
| `paper/v1/tables/full_draws.tex` | `2a011b32f266e719050edc552ea4cb3903f02d0b174a21e3b986047bb2488006` | unchanged |
| `paper/v1/tables/full_forecasts.tex` | `08544e712abb3d5c289fbccadc2c5e413489651e03adcf5eb33501657f744a8b` | unchanged |
| `paper/v1/tables/full_m12b.tex` | `f81d58a3cae345a068f6cf7a80789e9bded67174d64f65c4a4133c2efc181035` | unchanged |
| `paper/v1/tables/full_selpin.tex` | `12befa96b34cbcdb5faa8283f972e7447999839a060a3fe2bc3f8967d52954f6` | unchanged |
| `paper/v1/tables/g0_gates.tex` | `447f5a64c8a2944557e0f591782d7b17a814531cccbd94d691437c7ae8ba3180` | unchanged |
| `paper/v1/tables/gap_summary.tex` | `3b767cc7aa774a6d7bdedd070eadafa652fec22d1308282ab68c1c82c92b3126` | unchanged |
| `paper/v1/tables/gates_full.tex` | `ecd7d9d75c382bc23dea8e0280a24ee3cc11e4b6f9fb50c943b5efaf3f0a12ca` | unchanged |
| `paper/v1/tables/licences.tex` | `d2aa609c083de4f4a245a919958e0a5b16e1294089ace198f5c6352f20847978` | cleaned copy |
| `paper/v1/tables/stageA.tex` | `29fc05e6fc73cf416f64431dbf0b2ae68de46e4375e9c36c9e895903cd6b7fd0` | unchanged |
| `paper/v1/tables/stageB.tex` | `18b2cb8273c3d3d41a66805e275f17ff2d0e9548194d6e1eb853dcb6e326ef70` | unchanged |
| `paper/v1/tables/stageC.tex` | `9b8ed09bdc8f5ecf3aee8a900be0acd95ede3e6197c7dcbbf6082f3d547f3591` | unchanged |
| `paper/v1/tables/theory_status.tex` | `80e985dcc177a72c5613bd8ba85de13a5abef7ca0db9d7eb8e5526484ff03cc9` | unchanged |
| `phase5/adapt_extras.py` | `69bd5bb265be1f791761c210d6a1f6b82fdaa8804fe3e36d524c9be0f0e264a6` | cleaned copy |
| `phase5/eval_windows.py` | `0f909d1e23c2e1bd3ec3765778ddf927ad2e3ccc036a6c1eadce8e822f2ecb41` | cleaned copy |
| `phase5/grad_snr.py` | `93d09556f5ce3b9b36dc3fd06fe813d6c883d91c96f9539d0c1b5963ac2c9cb5` | cleaned copy |
| `phase6/adapt_extras.py` | `2d4eeb705556d2ea966ab1dee1a2880a52135e4cf6c9498fcd937c5f9b4e94d1` | cleaned copy |
| `phase6/amendment_A1_post_freeze.md` | `096aa8ac1295374e51a1ae909a054822db92bc42320dc4fab8db7a5d4bba4a57` | not included |
| `phase6/amendment_A2_post_freeze.md` | `108a7add570faf4bfcab2a22229aa08844af62d2d969d0f2fbefa74ca58ea7fb` | not included |
| `phase6/amendment_A3_post_freeze.md` | `48b8d72a52acaba9d4884a2660d1b2e8e020a395e0daffb3647caf4b68043a12` | not included |
| `phase6/amendment_A4_post_freeze.md` | `3d7aae95950a3657442016fde45b99f48c161a4e9f20f9b396924df6836cf036` | not included |
| `phase6/analyze_confirm.py` | `0d82526e1e751230e9144ac28ebb4c07b4157ba91192c7fd14453a746d613043` | cleaned copy |
| `phase6/analyze_confirm_ext.py` | `92a05a2045839c2a12432edfffcd49186b3984dafdb15d0d6235267b0a7ba26f` | cleaned copy |
| `phase6/assumption_audit.py` | `39adede34e6922f0d5f2afeff2dc4437d9a92602d26b4f764d8126e1c97de6d8` | cleaned copy |
| `phase6/budget_v13.py` | `64d7b082d02bb60f3444c381e90fd87dac1fb7f1edfc0940545385fa782e59e5` | not included |
| `phase6/c1de_milp.py` | `68e2284160da721a27694d7e14ba82f39d4137a874e5b55116a07fc8d3f8f140` | cleaned copy |
| `phase6/chain6b.ps1` | `eee8ecffe1f81aa6e0e3394dcc86622a991dcd27ec02c39d7abc168071126f1e` | cleaned copy |
| `phase6/chain6b_util.py` | `e6f965838baf88ff6eb6bbdd5e835c22620609b982ca417f989c28331a019849` | cleaned copy |
| `phase6/ckpt_pins.json` | `9106f4a26e7cc1295d133ce1b35932588d596e7ac1bedc57d1113c6a513f31cf` | cleaned copy |
| `phase6/confirm_plan.py` | `757a94865ee1b02edfacdf18c209cace3ed0faf2b70c892cdbc1192d4b6d24a6` | cleaned copy |
| (phase6/decision record, part 2, name withheld) | `3d9d34b5a361a0fb931a3e7673e757766e242ae3482e420faab821d028aa1840` | not included |
| (phase6/decision record, part 3, name withheld) | `779f5143cead4ed7fa7c442081f475f06c44fe01a089ba00767e82995f262829` | not included |
| `phase6/dose_draws.py` | `bbb3c5c03dfb9cdf80f7e08740eabc7554a1fbbcbdc4525f101b34f20562aaa2` | cleaned copy |
| `phase6/forecast_io.py` | `c5a461aa038e72a827d215e6f91c854b5f2d30641e9816fa49c4bfb3d60c2983` | unchanged |
| `phase6/forecast_probe.py` | `3e1cf5b78c382f9239b7e0e75dae3ceda4b81b415f7631cc679aca958d47a38e` | unchanged |
| `phase6/forecasts.py` | `035672940515d8590163166210e3e7c51d098e479ad898c097d9bed9ceac738f` | cleaned copy |
| `phase6/g0_b3.ps1` | `ccf11b15429d8ccfde9845256278ebc1d9695b0fb980165ad4efd9d17a5bcabe` | cleaned copy |
| `phase6/g0_gate_config_b3.json` | `dcd797659c49fc00bfeee0af9db2a0a5aa616ae5cee631a8b6b71d65e2884dfb` | cleaned copy |
| `phase6/g0_moe_b3.json` | `8624872754afc4d50eece3e501f097e73d41e75fa0a0ee45d8906447f3bc7943` | cleaned copy |
| `phase6/g0_probe_v2_orig.py` | `db99a6db2371ca40123655ed4eea797cbea012e4dabb705928bd81fd522a2f95` | cleaned copy |
| `phase6/g0_rerun_compare.py` | `24c5c08fd42e9b7b0f3e1579b973fdb6aa28e3c77fbc1b92af4963044f80a231` | cleaned copy |
| `phase6/g1_gate.py` | `63b4ec7a9e1742846847d1bcccd5a2283aa9f7eadcf782a1394a8056e25986e7` | cleaned copy |
| `phase6/g1g2_config.json` | `298b74d9da035f12f275ae008044c4d8a11a4de55760c82da5758dd826280520` | cleaned copy |
| `phase6/g1g2_config_MOCK.json` | `a53b8511cea95c97ae300367f960202ff8d3f71d6268a4f690eb93cba384c750` | not included |
| `phase6/g1g2_plan.py` | `de361c6406f2d711214ce4cfe60ba60a2be30806fab48e44a480cd36562c1339` | cleaned copy |
| `phase6/g1g2_spec.json` | `cf6ba4ea342b7aae5468736cedf531b0cb8d6aea4dadb7166f604e2485ce29dd` | not included |
| `phase6/g2_gate.py` | `16a8709ea6bae9dda11ac1646d492db739465ed8cce45eb79d921a8d0b58c825` | unchanged |
| `phase6/gate_record_G0_registered.json` | `9259ddd619332de2a6ce72e6ba18458a36dcfa86cd81ff9a6965a4a46d978518` | not included |
| `phase6/gate_rules_v13.py` | `654c5ff8883644d0d5d4e0f90b46c8ae5bbd4d9d086473225e00be0a5fa4e23c` | cleaned copy |
| `phase6/hooks_after_B.ps1` | `8ec1a2a860ecdc5232111cc9002ddfee96ad50935065407e3db58740c1d69540` | cleaned copy |
| `phase6/mock_chain6b.py` | `798d359b9940b6311ecfaaff52dcf1e5200035db54c497f1933a74a0906adaf2` | cleaned copy |
| `phase6/mock_confirm.py` | `b16a1f7f09fe2cdce3cfcd42070a783b59cfb1ae7c15d448682040e41df7da51` | cleaned copy |
| `phase6/mock_g1g2.py` | `ad2eede870e5b5c43fe7cf8058fff121fe7a785e85e8906283434105f0955b33` | unchanged |
| `phase6/nestor_books_feasibility.py` | `8739b64cdfc744a17920e077988c8c867a8551685f949e06941cc3f7b482fefa` | cleaned copy |
| `phase6/phase6_report_v13.md` | `a739d4237480c3745c712ae7aa5e7c9f4b66c7fbb1655e58966df7773e382b66` | not included |
| `phase6/pins_check.py` | `f849b2a5f6f3b0606800986727b4afa26fd3b102d2ba89d14c6fbdc6e49683d3` | cleaned copy |
| `phase6/r8_eval_equivalence.py` | `c23a3eccd3790a35233da4328809dd21328c2b3b01c1524f0d685e317d50a806` | cleaned copy |
| `phase6/run_continual.py` | `a13ff3dd14c66387d1b9773672e9c49c1f4898d3c394c468d89843ff8bb66508` | cleaned copy |
| `phase6/run_entanglement.py` | `8813f0ad251a6ff3dff971b42e7e5f2bd53f8b7f100fe07f9ae34c58adcca4d7` | cleaned copy |
| `phase6/stageB_windows.py` | `06ac8da92342b95ea8526464a6c422df00eb15fab78a427b61aa3220f259eb21` | unchanged |
| `phase6/test_analyze_confirm.py` | `4198ed2c33d62a4faa6788052579da201bdbb1d21b327942d6c620fa42755d86` | cleaned copy |
| `phase6/test_audit_realized.py` | `739f60d5aa289cd9a095289afe351e5795e00c84d93bf86408edddd197e30ab2` | unchanged |
| `phase6/test_c1de_milp.py` | `98d6aa58a11d60cb18c1c137a37afd46d1137a1b9e5b1b5a805c87806e2ad1d1` | cleaned copy |
| `phase6/test_c3_scope.py` | `83b80a16812bb7125563d82b08bff27e933f2847ed55958757466f5a2adcab3a` | cleaned copy |
| `phase6/test_forecast_probe.py` | `b97f0e46642353be144eed25653838b5e7bca0fa32912f6c9b1ca5a3cc3b3681` | unchanged |
| `phase6/test_gates.py` | `f464e55604c6e02b62e3f50b70fdc237ffef0e387eeb0f5c1033b7b8c50cda78` | unchanged |
| `phase6/test_p16_analysis.py` | `1e2ca86263523f06c5ce5a96c680925fafa475b35a172c7577242b52b5123368` | cleaned copy |
| `phase6/test_p16_stop.py` | `df0cfaa78d0ff62452cf0cfa78dc30e2a75115f052c4ef67c446333f8b8d0187` | cleaned copy |
| `phase6/test_phase6.py` | `9b0ac169b901650d4f5b1430c94a1f3cc59a48c94484110400be9db594e1c072` | cleaned copy |
| `phase6/test_r8_eval_equivalence.py` | `d81edc31daed14c330ed916c9bd443087ccb2960b90cfce4d832e39d1fc01391` | unchanged |
| `phase6/test_wd_only_a2.py` | `ef5b5ff92adbe161f540897f30546c9cd703188cc9f8eff8336790d692e1964a` | unchanged |
| `phase6/test_wd_only_r9.py` | `9f56ed3dd8d682c7d72b20776352bde30a8d3efc24140790b319ee888019e2dd` | cleaned copy |
| `phase6/wd_only_check.py` | `1537b77dcea12b2b7c1d82df37e04c084882c8162c25528ff924be7f11185171` | cleaned copy |
| `phase6/weight_controls.py` | `49e9f45b8f252ae887b49f9e309d804df8cc0e439dd859fb7f0c4536272caf6a` | cleaned copy |
| `pins_check.py` | `f849b2a5f6f3b0606800986727b4afa26fd3b102d2ba89d14c6fbdc6e49683d3` | cleaned copy |
| `power_sim_v1.py` | `d9c21f3b033e023b3e3f39fca21fee9094348b03a751a048ac1932b14817bf4e` | cleaned copy |
| `prep_all_streams.py` | `3bd0796ca1a7f5dc11fae3a46e40bed6cd5a87d7ff44cc3d2153b313aeb0aa11` | cleaned copy |
| `prep_streams.py` | `c13b7eb7a03923a166b89602bcf40fc93978f851824ecc14dcee1c0887e3f9c9` | cleaned copy |
| `prereg_v13/change_log_v1.3.md` | `38153538a1464a4898d8ddbc08f7b3e9eed5020e7cd130725441ac05211a1274` | not included |
| `prereg_v13/deviations_post_freeze.md` | `5ff4f610378202f476e2e23d6a3685ca476f47e41ed17fc4e0aa77a8aaeaf78f` | not included |
| `prereg_v13/power_sim_v11.py` | `a27b5b644a356ee778655c6b5ba616d9a95b9961dc953f66f8536491870cd16a` | not included |
| `prereg_v13/power_v13.py` | `8864f9cbcaec073aa90e9cba503baf96c8aab372182669fad53834cf0b0ce6a6` | not included |
| `prereg_v13/preregistration_v1.3_final.md` | `b01bf1dc824567926e4007d35006f32fe76939e14565ad8ca7b0a6f2dddebe3d` | not included |
| `prereg_v13/preregistration_v1.3_final.md.sha256` | `70e60ce373bc26f6e2fa8f3996e0f9418d094380d651a4690e83a116da1e952a` | not included |
| `probe_alloc.py` | `ee08f48a4e0afa4c595300729ed3b857245da8fff6a94e438e8352a760b8276e` | unchanged |
| `probe_mem.py` | `725a96e2506fb5539d8c13f0763e44376ca0613670b8aaf857aaf4bdab9c743e` | unchanged |
| `pycode_tok.py` | `5bf456df8f7c01a5bf09dc05227126abb149897cf1e6d344d9d9963c6c7de8a1` | unchanged |
| `reassemble_ckpt.py` | `5a1b0e0dfab8a7f2e0e3f5653a410828527db83807d4041dad39c2d2bbebe614` | unchanged |
| `rebuild_env.ps1` | `851b4af2ac089ecaaf3321f503e68acebffbc2cc74dae432625dc0b6d9e473ee` | cleaned copy |
| `results/a1_wd_only_checks.json` | `3bf7649b5e17f4f3fbb1337959f686ec9bbbf740f424d7da31af1ba3504c87f5` | unchanged |
| `results/a2_acceptance.json` | `6d8fc6c4ebbbba5ca0d5b4c192f838bad4402f27ef41d546658e932dc94e59ad` | cleaned copy |
| `results/a4_acceptance.json` | `4a36d1cbe69b92d0b92841cf164a8a3c18699cf8109f5aa04ef5e3e93ef87d72` | unchanged |
| `results/analysis/analysis_confirm.json` | `d9b3e47598b2ac10745455917ef53251a114a70e5918aed584a53f58f577ae01` | cleaned copy |
| `results/analysis/analysis_confirm.json.sha256` | `47539aef05e9777e0fb842ecdc809dedbc30b78c1f437f921e53d3db8d8a4cec` | not included |
| `results/analysis/analysis_confirm.md` | `58cde788e25025f9818bef0bdc48b6d686c59e5b6459f8032561013cf205adac` | cleaned copy |
| `results/analysis_core/analysis_confirm.json` | `859849244c70fa5ac4ddd8a73ab574ec97cdec33c3de1d5da00da7c6811f09a1` | cleaned copy |
| `results/analysis_core/analysis_confirm.json.sha256` | `3123752fad6a7de086c9cc034e70a6c3f8d88b8356f48f05459649fced4edb4a` | not included |
| `results/analysis_core/analysis_confirm.md` | `c68decaf745f0b6f0a4290ece90740427977f016c98f24a1025b5a128b0e0dae` | cleaned copy |
| `results/c1de/c1de_moe_b1_german.json` | `b34bcc2a7694c5e01f610d79c1a4e655baee8adc44b5fe51e1e5b19df751f6da` | cleaned copy |
| `results/c1de/c1de_moe_b1_german.json.sha256` | `a9dd98510b35d420f4c05491279e52cccd57c9251fe848184f3cc14e35b4cc63` | not included |
| `results/c1de/c1de_moe_b2_german.json` | `57fb979a5556ec8c8cb1052192236e8c64b4f8c6ec8ba9520c981df9f671fe80` | cleaned copy |
| `results/c1de/c1de_moe_b2_german.json.sha256` | `d937b6a271edc507aacc46da3f34c7bcd06cbafe9a14451f48853d76235d8a21` | not included |
| `results/c1de/c1de_record.json` | `1f80cf5a9fde7ddef8948aa1a57b90c81137cec2c3815514fd71197cd2bff387` | not included |
| `results/confirm/CORE_DONE.json` | `0893ab74346ed309138673c2c59972ddd0a0c092e852baf6b057d6cc5c8b7b04` | unchanged |
| `results/dose/dose_draws.json` | `512c641681e9f40fac9393b46a288b4bf4035b37fe3df575c05f9224186310a6` | cleaned copy |
| `results/dose/dose_draws.json.sha256` | `da0addbaa46038f35d6530b6d4a30cc06743066c3f5b9b15849d4e402176ef80` | not included |
| `results/dose/dose_record.json` | `9758574d3881671b462efab7405726c8eae4b4017ae12c9ed74b0dfa50a72609` | not included |
| `results/entanglement/predictions_E1_E7.md` | `7f6f00984ce048e4f9a4329286d7421731fc00926695e5b417a869b750e41370` | not included |
| `results/exploratory/dmuon_step2.json` | `a7506db93c00fa2d016382a42a529b8ab51886a65a1d8da16b61b760aef450fa` | unchanged |
| `results/exploratory/dmuon_step2.py` | `a5ba451ac8a7aab82780f8c12ecc5df84c0880c14c1b4e30f30fdc2ad374d946` | cleaned copy |
| `results/exploratory/queue_c2step1.json` | `321e3fa04ce607f98e239baeaba6710e9d95edb6db82142e5bfaaaae04e19f59` | unchanged |
| `results/exploratory/queue_c2step2.json` | `fbbbba91ecdb481e46a3486a6cd925e6837177facaf33f2ae331c3bf90f375e6` | unchanged |
| `results/exploratory/queue_randx.json` | `7dc8ccc71c58218744d8acc7ffa8a004a90f8f25cd2417b2ee0e8b0c8c55e0a5` | unchanged |
| `results/exploratory/queue_state_c2step1.json` | `412d57fdb661c2c4c67ddb69c2eb59cd6192647f9f3f9d9f00eb7ca4582cfb38` | cleaned copy |
| `results/exploratory/queue_state_c2step2.json` | `ccf467c880e47ee74e8127343ddd08194d9b3b5136451fb5c56027529745ad10` | cleaned copy |
| `results/exploratory/queue_state_randx.json` | `efd3c67a79b82db42f9bb4d052e55160e6d06ddf28cdbe059c912ad7b96d7451` | unchanged |
| `results/exploratory/rand_extension.json` | `6ca2e5aa640cb2277c71d9b01d0d18e7f8e53c0cd3e0988ef1c311837ebc373e` | unchanged |
| `results/exploratory/rand_extension.py` | `c0120f9c63449ea56bcd3d9ac78b223566152f90a91a6ce47e1130c6dd5c67cf` | cleaned copy |
| `results/exploratory/run_both.ps1` | `9f319238378a36299948514f2006205818bbb9648a24c0d65ac687d24a2ed516` | cleaned copy |
| `results/exploratory/run_c2step1.ps1` | `8fdadb68268d43d1c08826f03d9a1520b925f73af26abe886802fc1bcbd722da` | cleaned copy |
| `results/exploratory/run_c2step1_nowait.ps1` | `e08dc5d4cc473c004d25066653249bcfca5ee10be397a1fb7478cabcfdba8849` | cleaned copy |
| `results/exploratory/run_c2step2.ps1` | `1cc92a8b21450c9c7d1431a43508212634b031616168174edf2814abfec6e812` | cleaned copy |
| `results/exploratory/run_randx.ps1` | `5d13d8b6f89c8cda9f0d3c876d7e5618e9e8dc7dd655906596b3c6d83d3ac5dc` | cleaned copy |
| `results/forecast/forecast_units.json.sha256` | `802bda02ae110b10c5eb6550e16a25b7b1c303b707d7c6dfdcdd1b9719432aab` | not included |
| `results/gap_trajectory/gap_analysis.py` | `6a57cb328a6023eb72fade57c6529592f8d7ca3802af06a8fe99411b9c560b28` | cleaned copy |
| `results/nestor_books_draws.json.sha256` | `96169c6e406cd48776d405f57c02636b7def3728ea85c6e35b09bfb709c07b0e` | not included |
| `results/nestor_books_feasibility.json` | `d1db32aed649d5f78eee40de44ffe8a6659890790aa6becb1977f428ab9bf248` | not included |
| `results/stage_c_preview/nestor_books_draws_cpu.json.sha256` | `709f909ee379aa2d90757b2e0bd87b2265a8ddc47065357a16b0c5250aa3270a` | not included |
| `results/stage_c_preview/nestor_books_feasibility_cpu.json` | `3f1f7296adba0ff126918ab17bf01cc00833390a8c03446b591dc810badebd7a` | not included |
| `routing_stats.py` | `3b46d844d3bc9af14dc17649eb5ab450e577e13f94daa83e885166bf3c0ab21f` | cleaned copy |
| `run_continual.py` | `a13ff3dd14c66387d1b9773672e9c49c1f4898d3c394c468d89843ff8bb66508` | cleaned copy |
| `run_entanglement.py` | `8813f0ad251a6ff3dff971b42e7e5f2bd53f8b7f100fe07f9ae34c58adcca4d7` | cleaned copy |
| `run_exp.py` | `6394d7426d7e62fb231b3d19360561fee1005d06fa404d7ce970dea365c85a6a` | cleaned copy |
| `run_pretrain_queue.ps1` | `11202566608e8a53398ce31f74289364d16191ba7aa14da655e317ea9838da25` | unchanged |
| `run_queue.ps1` | `2b42f3b9f847dd14d53f225441769c6dab872ec1f8b4a337c6c6005a91510980` | cleaned copy |
| `run_queue.py` | `f535c41a19de90802c9d104865da5e0794b363dcc24f4f883b05ee358f172890` | unchanged |
| `signflip_lookup_v1.csv` | `0c2e36cc1a546d611697c9861270895b6e70363c9d735983f4d6331e0b2bab50` | unchanged |
| `spotcheck.py` | `76ff47e9edf51b8f5c2912da82c2415ce70b305b3385955fcef67e930abe7c78` | unchanged |
| `stageB_windows.py` | `06ac8da92342b95ea8526464a6c422df00eb15fab78a427b61aa3220f259eb21` | unchanged |
| `subset_adapt.py` | `4b86df24add074b3fc3d04c318a837974403cb90e5d6b90cdbec97c2d9fe4e27` | unchanged |
| `test_analyze_confirm.py` | `4198ed2c33d62a4faa6788052579da201bdbb1d21b327942d6c620fa42755d86` | cleaned copy |
| `test_audit_realized.py` | `739f60d5aa289cd9a095289afe351e5795e00c84d93bf86408edddd197e30ab2` | unchanged |
| `test_c1de_milp.py` | `98d6aa58a11d60cb18c1c137a37afd46d1137a1b9e5b1b5a805c87806e2ad1d1` | cleaned copy |
| `test_c3_scope.py` | `83b80a16812bb7125563d82b08bff27e933f2847ed55958757466f5a2adcab3a` | cleaned copy |
| `test_compile.py` | `d2a9c82ccc1c89ffe3b95be526781d8eab6f2fe986742f70fa5270de646c8fcb` | unchanged |
| `test_forecast_probe.py` | `b97f0e46642353be144eed25653838b5e7bca0fa32912f6c9b1ca5a3cc3b3681` | unchanged |
| `test_gates.py` | `f464e55604c6e02b62e3f50b70fdc237ffef0e387eeb0f5c1033b7b8c50cda78` | unchanged |
| `test_memguard.py` | `2e74a66aa8c2f3ea9165a00ec751a668df13d5b24002e633aa31b8fa87391d11` | cleaned copy |
| `test_phase3.py` | `cb8dc65f3d2dd233990324b4f1a231c4c84053991dfc0e3a2cdfb7cc3f5ad578` | cleaned copy |
| `test_phase4.py` | `45d5b1d00b2a9a7e6a6c26a0b11eb569b902d48a950d3bd049efb56378511d53` | cleaned copy |
| `test_phase5_torch.py` | `e02d49374bd34f9f7dcebd87de14702d3f14ad4bd209a6f13f580f059a777600` | unchanged |
| `test_phase6.py` | `9b0ac169b901650d4f5b1430c94a1f3cc59a48c94484110400be9db594e1c072` | cleaned copy (amended after the freeze) |
| `test_sdpa.py` | `88f0a986db299b4f016fdc135a065438a9e1809f3727ab1e26a132a527cc5c8f` | unchanged |
| `test_subset_adapt.py` | `a13b4eacaa2722d4dd6a6ef5c08ca75cb9885e7bc337b35d50fc700a0cef2efa` | cleaned copy |
| `theory/v4/entanglement.py` | `32305dd63c3bded9c1534606b70fe46bba5bf9d784c073d9fb6755e051899d71` | unchanged |
| `theta0_checks.py` | `1a3a240a4d7138a0d8bbd71cb137b9b2354d2e54244923ba14aa9caf708aa2c1` | cleaned copy |
| `tiny_experiments.py` | `94c2b0d0e3016685596fffce1b3c479cfcce3df3e44db1e64f54f6ac513a4b14` | unchanged |
| `tok_domain.py` | `664d6f434f4fb2e61899660f871036fccbcfdbbf540c0ba6b5fd760550cc0c46` | cleaned copy |
| `tok_files.py` | `f7ca1f6440f893b5b96fac95b52022e23b39969faf15dbb0e5a06f27c83b8c96` | cleaned copy |
| `weight_controls.py` | `49e9f45b8f252ae887b49f9e309d804df8cc0e439dd859fb7f0c4536272caf6a` | cleaned copy (amended after the freeze) |

## Exploratory extension (`extension_5b/`)

The table lists the files of the exploratory extension in `extension_5b/` (Section 5.6, Appendix J and record X-1 of
the paper) with the SHA-256 of their originals: the code bundle that ran on the MI300X (archive SHA-256
`f5cb4797e219d116a330ad1781581e401aa52cdbac8e046aaba8305f418b268c`), the code of the work after pretraining and of
the forgetting test from the 5B-token bases, the results folder of the accelerator without the checkpoints, the
results, per-window files and notes of the forgetting test, the analysis scripts, the data file, the figures and the
report (407 files: 34 included as cleaned copies, 367 included unchanged, 3 standalone copies, 3 regenerated files).
`extension_5b/README.md` was written for this repository and is not listed. A cleaned copy differs from its original
as described in the README (local paths and a few comments, docstrings and messages). A standalone copy contains
the original functions and a command-line entry point that reads the published files; in `analysis/make_report.py`
one message was also edited. A regenerated file was written by these scripts from the published files: the data
file has the same numbers as the original and differs in its recorded source paths, and the two report files differ
from their originals in one sentence and, in the Markdown file, in the two figure links. `code/bundle/scripts/common.sh`
is listed with the value of the version that ran, which has one line more than the bundle (`CODE_SHA256SUMS` lists
the bundle value `b18917157b5d451d2d3a4a0c61982aec60368131ef8ec00b4a48485c00504e7b`; see `extension_5b/README.md`).
The 22 checkpoints and the 199 files of the bundle that are not included are listed with their SHA-256 values in
`extension_5b/results/mi300x/SHA256SUMS` and `extension_5b/code/bundle/CODE_SHA256SUMS`.

| File | SHA-256 | In this repository |
|---|---|---|
| `extension_5b/analysis/build_data.py` | `ffc0cf0e3881e390fb34e054beae92518f5f2c655ad150738489d1e76aac0a6a` | standalone copy |
| `extension_5b/analysis/make_figures.py` | `cf5a41bcf162b3b774bc95a8c71585dd80b8a64023239c8790031976ff01e10a` | standalone copy |
| `extension_5b/analysis/make_report.py` | `80f82090ebe8cd3a6f998e7afbea8f279880abdf1a48cc1632ad89020e43cb17` | standalone copy |
| `extension_5b/code/bundle/CODE_SHA256SUMS` | `bceb6c1d2880a1273043e727a88d292601106dd9d1dbdb8391c995a86c219891` | unchanged |
| `extension_5b/code/bundle/compat.py` | `33a34c09b1d75180fb4a877ea0ee8a8ad64d285cce5416bc5b28c18683f81903` | unchanged |
| `extension_5b/code/bundle/conftest.py` | `93497ae432770eb1374cc081ee554407a69df1aed54c682f7fe94421c093fdef` | unchanged |
| `extension_5b/code/bundle/dl_dclm2.py` | `246fe2c8a9b6b1e5616d09bc953b69b580049f82b637d7d640af129c6a84e70f` | unchanged |
| `extension_5b/code/bundle/docs/plan_mi300x_exploratory.md` | `8e529b0499244cd32d11f657ffe4b5d34efe2ca3acc59235e424d9052da07d1f` | unchanged |
| `extension_5b/code/bundle/eval_ckpt.py` | `6a610c2a69fc0b1cf311bcba5640b6e3412537c77d75d284e89869d28045beae` | unchanged |
| `extension_5b/code/bundle/eval_ckpt_chunked.py` | `d5fa4612cd6baf73a024114059b68bbd4482335354a86864ea66fa691dd831aa` | cleaned copy |
| `extension_5b/code/bundle/parse_logs.py` | `e7d3b994c8eb54e8c2186df402950feefd909f367b29f03470565fbaae679f2d` | unchanged |
| `extension_5b/code/bundle/ref/reference_values.json` | `64a19166655591955c5c3673c26d47af964f6a199e206348340166d50b1933f3` | unchanged |
| `extension_5b/code/bundle/run_continual.py` | `16b6fdafef15fbd886ed05df8e8876a961fe28286e5c348923c9861ffe7fec6b` | cleaned copy |
| `extension_5b/code/bundle/run_exp.py` | `523572c82d037af087f1308a55fb99a7b70fbbf8b4658e92371ca8d54b558f09` | cleaned copy |
| `extension_5b/code/bundle/scripts/common.sh` | `6288878c75185671848dd7a7e111641c49ea1f8ec57177b6348d6226aa08a77d` | unchanged |
| `extension_5b/code/bundle/scripts/fetch_data.sh` | `3ff07eeabfc0868722e88e5ed0a3c4cdb1f09f166b7905fccc63d87616913eda` | unchanged |
| `extension_5b/code/bundle/scripts/final_eval.sh` | `55d16fb5cf89adc21d87a91be2b6697495ab4e5af9fb48dae37bbe8834ec1c5b` | unchanged |
| `extension_5b/code/bundle/scripts/host_container.sh` | `62818c40adf8d68e65662917b412a96013c2d551b3b79737c2c77c28048f7b0e` | unchanged |
| `extension_5b/code/bundle/scripts/setup.sh` | `2b8b212d0735205c30b0d7841a9404bb6b9b741bde24f534af34084ee5182d05` | unchanged |
| `extension_5b/code/bundle/scripts/stage0_equivalence.sh` | `07333e7abafd5f8084a6f2ee96b244d121c0347aa5d9c7f3668c6556f355300b` | unchanged |
| `extension_5b/code/bundle/scripts/stage0_throughput.sh` | `cab2b8c888471506ad44bed9e67d66dc11b31e4a2d0cc591afb38dd474a6cab5` | unchanged |
| `extension_5b/code/bundle/scripts/stage1_ctxext.sh` | `ec634706a83ccc85e39bf0b909316f39cb5373cbfc7703f70fad812179584d81` | unchanged |
| `extension_5b/code/bundle/scripts/stage2_pretrain.sh` | `f45e35ef044d01aec9ef1ddadad5ef795905447b4085c17155e44c7e7dcd9ee1` | unchanged |
| `extension_5b/code/bundle/scripts/status.sh` | `21b9ebf103426119924f3aa8a987071ed595f5088c7da25d38e2c261b742c3f3` | unchanged |
| `extension_5b/code/bundle/scripts/sync_back.ps1` | `2efdad46614e048241a3f4b2fa6370863a6ccc1b9bea467dfb0c008b4eb1a71c` | cleaned copy |
| `extension_5b/code/bundle/scripts/upload.ps1` | `6421c0cbc4ab22aa6880a1f88721d55b09fe590b6a6151a77b4ad703433e1deb` | cleaned copy |
| `extension_5b/code/bundle/shim/nestor/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | unchanged |
| `extension_5b/code/bundle/shim/nestor/data/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | unchanged |
| `extension_5b/code/bundle/shim/nestor/data/token_documents.py` | `d82704ff1c9ec4a7b137e72b08a3cba31ee97549720c4f1d327569afd566ad5c` | unchanged |
| `extension_5b/code/bundle/tok_files.py` | `47104a83dee6c5153511113158a5d8074a4f4f90815becc83c29f8190b340cf6` | cleaned copy |
| `extension_5b/code/bundle/tools_mi300x/choose_last.py` | `9bf0977444d88f7c2bb4da1513e84db44537aadf318385984d1f2bb0ce450a31` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/choose_target.py` | `8d2f522e0c9759f044868515b8a8f057642df3990aee1e5a78993e7f0daadf10` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/compare_equiv.py` | `df790d218c0fa972b070ce5dbdd444fa78a2e3dca3e2c311c28d0fd0ed36e5d7` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/ctxext_mi300x.py` | `0a4df46db63a733d9b1f30913bfe809eaf6c3a4d266766824620af4d9da9d87b` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/data_build.py` | `9da2f0cc1a2eb4db36eba46fa9f0ddee50464fc7cddc6da011fcd0a7d201be10` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/eval_run.py` | `c7e87adcd8f384eecd208836d66907af76efee6055521606861fd80d3bfc48f5` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/export_slim.py` | `dd969e801c84dce3f27ab817a502849611bdeffd7bdb4bf22a222b4ac79f4247` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/fetch_dclm.py` | `2d93387865083dbcee2a026cd16134f40a90633e9ccad26d5e934f74b2b872cb` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/guard.py` | `cc49e5f92575479296c4d314003f79cbbd645ee114bed3445e1499e78c066af5` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/probe_rocm.py` | `3bbb4ec6e5c948285a056d41eadecc35d8aaa7361434f9cea69013ae3e7032bf` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/run_short.py` | `479fa27d7b1ed4fb6befb7cb30003afaf29a0267bd5fd4e929debb34c37e0cca` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/site/sitecustomize.py` | `f852b79758b7d242a5dc68e7fcd99c0127ddd83f1b071e9f0e16b368fdd6850d` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/smoke_tiny.py` | `50964ebb1d6c1fb245e5a86a06a196e4a47230df9c89b122b4e0d0e8edbe9b58` | unchanged |
| `extension_5b/code/bundle/tools_mi300x/summarize_mi300x.py` | `576c1a6ea529d7746b8501a74889911c78457ad06ce0afa4ad2140fc7ce7bda5` | unchanged |
| `extension_5b/code/bundle/verify_bin.py` | `4b901653c72b016d3fc64c8fc83ba2f20390ff85867b47619a6b48bab48d084c` | unchanged |
| `extension_5b/code/postfinal/c5b_dry_check.py` | `a226a90ed5935e7c78b82f29d43ce38a7cdeefd953ba546d6838e98607caec25` | unchanged |
| `extension_5b/code/postfinal/check_windows.py` | `8a2f772680e39e25238da484aa5ac0bbf625780cd53d48871689dc5a3d4c7384` | unchanged |
| `extension_5b/code/postfinal/eval_windows.py` | `705d53026c2677e67f88a19c7c61bee7510e2fb6b2f182836114fda70459679a` | unchanged |
| `extension_5b/code/postfinal/manifest_protected.py` | `1c5f879c2302271944c2b163bd1f05867586de5f06756a9fdfa00c26539f5296` | unchanged |
| `extension_5b/code/postfinal/pins_c5b_moe.json` | `fae50f312ca99595ac21c1411e882e156ddceaa46f0088a44615dcdd82c897e2` | unchanged |
| `extension_5b/code/postfinal/pins_c5b_nestor.json` | `baae72fcba0c490cb5abd1254f7dedb1f572d6fc2deeaa262d1b1f986d497832` | unchanged |
| `extension_5b/code/postfinal/run_postfinal.sh` | `766c3abffe0020d03df557dee524a212e8641a59fcb4b288e524c15c3fc7b98e` | unchanged |
| `extension_5b/code/postfinal/run_stageC5b.sh` | `f5c5adccf7cc9393235e36542a1f39e54c8514afa50cf5e77d7e1a555a834d48` | unchanged |
| `extension_5b/code/postfinal/run_windows.sh` | `78ace6ff5578b5d704ccb0af443a597a7d5a22945b16a560f00c83652bec3fae` | unchanged |
| `extension_5b/code/postfinal/selftest_windows.sh` | `01e29edfc7e40911f631b64d24b6300060311ca97599f236b11f4b834e2da545` | unchanged |
| `extension_5b/code/stageB5b/launch_stageB5b.ps1` | `e6b62af87b1b544bd1c09091a184f287c00ef49db08e2a59100b5634a43bb9d1` | cleaned copy |
| `extension_5b/code/stageB5b/tools/check_stageB5b.py` | `26a06c56f6db08969a0ca47126b611b6d90ab021d3a542d9bd8e494693e5531d` | unchanged |
| `extension_5b/code/stageB5b/tools/isolation_snapshot.py` | `3547b53c3aaab16d7a3e5e4edc7ee9a3593689a09dd66a16a3562d7141192cdb` | cleaned copy |
| `extension_5b/code/stageB5b/tools/stageB5b_compare.py` | `7053826bc35d42c2eb22cf35300e9411eb4cbcd7849b3ced27ef3dd9a431c38c` | unchanged |
| `extension_5b/code/stageB5b/tools/stageB5b_note.py` | `1f8ef43704985639c603aa365da17cf58e5096108266634b92e0ddd27c159fd9` | cleaned copy |
| `extension_5b/code/stageB5b/tools/stageB5b_window_ci.py` | `274b043d94de1c79fa849a183fc46cf3c3d4140666328ea23ca914dd9422aeef` | cleaned copy |
| `extension_5b/figures/fig_budget_effects.png` | `e91929d354d1a7094e2687e648454c39c267a35edabf545c044116884d0d725a` | unchanged |
| `extension_5b/figures/fig_stage2_gap.png` | `a0fd893df0c48104db8e221b1ff7346c3371cb2a993ae6056e8e2b20c70d1f1e` | unchanged |
| `extension_5b/report/MI300X_extension_report.md` | `913467e9eabaa520cdf436aa2f3e17a5ab5581446042b7eb9d7c72bd36a3414c` | regenerated |
| `extension_5b/report/MI300X_extension_report.pdf` | `edcc27316bdf854c5cc0032dedcca0879674facb744c9524117ccaa45e8b1e3e` | regenerated |
| `extension_5b/results/methods/methods_verification_mi300x_postfinal.md` | `74f5f4c55fe37f962abe065dadbe176d1015e4baf93e9b8238687fbe829eeb1c` | cleaned copy |
| `extension_5b/results/methods/stageB5b_methods_verification.md` | `eb7b053ba46c9687714b9d5855def27a0ffb1e41fa10270ce28c51f2bbc39187` | cleaned copy |
| `extension_5b/results/mi300x/SHA256SUMS` | `dfbb99576b8ad133a098bf174035cfcc6ffb478cfec8a547e6d85ff74ad1831c` | unchanged |
| `extension_5b/results/mi300x/choose_last.json` | `dd86a23aecbc2510e8488ea84cbff233c3caae8ec1d86723f52951bb67df0341` | unchanged |
| `extension_5b/results/mi300x/dclm_train_g01_000_046.bin.record.json` | `44b9d9286f5e5480f205ef0eb82d64668060023b6799c4a37fe83bdc00250161` | unchanged |
| `extension_5b/results/mi300x/evals_stage0.jsonl` | `900051573fe3e45a0c47a4afb790f00fed31e96f0bddc51fad0aede79b7382b5` | unchanged |
| `extension_5b/results/mi300x/evals_stage2.jsonl` | `ef3a75d3b8a12219e7edbe92aa6d6353ffb418a661c7721285f3ee6b2dac712c` | unchanged |
| `extension_5b/results/mi300x/export/moe_100m_lt5b_final_slim.pt.json` | `fd4bbf512c4edd423e4dd3e88736c61c999ccb65300bf18f00010d0f5e6569f3` | unchanged |
| `extension_5b/results/mi300x/export/moe_100m_lt5b_step00001908_slim.pt.json` | `8304f1a96013d82359ec7b227be9e928e12c1654d1679e56a417d373e72b952e` | unchanged |
| `extension_5b/results/mi300x/export/moe_100m_lt5b_step00003816_slim.pt.json` | `6fb1d934dce065019d3245f6aeeb2fac3e2e790a9edccd56213f6791005339a8` | unchanged |
| `extension_5b/results/mi300x/export/moe_100m_lt5b_step00007632_slim.pt.json` | `b9d5779210b908eeb4002e9b8ff0e73735a6af686c9d1d29a88439676af7dfdb` | unchanged |
| `extension_5b/results/mi300x/export/moe_100m_lt5b_step00011448_slim.pt.json` | `adffbfa33704e053f277f23c7b19e8f5d7d17f3e0306a3081f79b59a13956102` | unchanged |
| `extension_5b/results/mi300x/export/nestor_100m_lt5b_final_slim.pt.json` | `2ac09e81ae8af2c3d98b4590a324ce0b7a60d0539bab66ad737e1b52630b0c14` | unchanged |
| `extension_5b/results/mi300x/export/nestor_100m_lt5b_step00001908_slim.pt.json` | `249f26bc8b004c5d6d1302522779f4e0f6a48e94e35ade5d8781f59f1b372b39` | unchanged |
| `extension_5b/results/mi300x/export/nestor_100m_lt5b_step00003816_slim.pt.json` | `4d38ad3e5b75c50b08d4d207a45a100d30af7e7cd78a1ccb855d73738eeb019e` | unchanged |
| `extension_5b/results/mi300x/export/nestor_100m_lt5b_step00007632_slim.pt.json` | `edadda2080dcab3520bb6a6ddeddbbaab8cc228112aa660fbd8a899045452436` | unchanged |
| `extension_5b/results/mi300x/export/nestor_100m_lt5b_step00011448_slim.pt.json` | `30b2f3ebda0315f1de494ecf0f6fd158f2faa8a73cef781243f0ddbf84ecbba9` | unchanged |
| `extension_5b/results/mi300x/export_stage1/moe_100m_ext16384_equal_tokens_m2_final_slim.pt.json` | `732b968d9af21f0cc5d97ca5ad6abddd68fa2cd805462a3c6dc7204a14c67536` | unchanged |
| `extension_5b/results/mi300x/export_stage1/moe_100m_ext8192_equal_tokens_m4_final_slim.pt.json` | `03beffa21865075a710c6f19399fd7eabc3e69ae237f84634e05f42716da1000` | unchanged |
| `extension_5b/results/mi300x/export_stage1/nestor_100m_ext16384_equal_flops_new_m2_final_slim.pt.json` | `1786b9a8749a4e1c0a55a8877d0cd2e624a7f3a6ee0e96eb161194a4605df938` | unchanged |
| `extension_5b/results/mi300x/export_stage1/nestor_100m_ext16384_equal_tokens_m2_final_slim.pt.json` | `3aaee21c0e83f56114bff503aad1e19388b41b9447e4a6b132e13d015c84d067` | unchanged |
| `extension_5b/results/mi300x/export_stage1/nestor_100m_ext8192_equal_flops_new_m4_final_slim.pt.json` | `a0888c2941f47e4bc2520dfa556cf17202e5a5494a2e1828f4caa69084fa469d` | unchanged |
| `extension_5b/results/mi300x/export_stage1/nestor_100m_ext8192_equal_tokens_m4_final_slim.pt.json` | `8d619ec956bb87a7e0ad4dba689767a3b8e8174ca862339bb19ecc5f74d6097c` | unchanged |
| `extension_5b/results/mi300x/export_stageC5b/moe_100m_lt5b_ext16384_equal_tokens_m2_final_slim.pt.json` | `63e81258412c7d6aa8370172fa28525d4a88875330baffc72fab733b428d6283` | unchanged |
| `extension_5b/results/mi300x/export_stageC5b/moe_100m_lt5b_ext8192_equal_tokens_m4_final_slim.pt.json` | `fc6f8a7db758b584f0271d8be98b833c672cec294019a7bc0120eb88d198b888` | unchanged |
| `extension_5b/results/mi300x/export_stageC5b/nestor_100m_lt5b_ext16384_equal_flops_new_m2_final_slim.pt.json` | `0d3626c56484293f8c96a03e7d6d3d3c352c4e46642a5bca8dd12630d444ae66` | unchanged |
| `extension_5b/results/mi300x/export_stageC5b/nestor_100m_lt5b_ext16384_equal_tokens_m2_final_slim.pt.json` | `6140c1bb31ea8864817c41376e35ba595f28e249bea20ef7a276d4c3a32a8f5e` | unchanged |
| `extension_5b/results/mi300x/export_stageC5b/nestor_100m_lt5b_ext8192_equal_flops_new_m4_final_slim.pt.json` | `482c617c8d75bfc8ef6b9777135b6350ffcc97d5fc4cc360a9251b4c1a73c4ab` | unchanged |
| `extension_5b/results/mi300x/export_stageC5b/nestor_100m_lt5b_ext8192_equal_tokens_m4_final_slim.pt.json` | `2093c42f94e66e1d251ecd8ca0c1b11b813610d5ebfae560bd2719a5177df05b` | unchanged |
| `extension_5b/results/mi300x/logs/chain12.log` | `0dfb4a5acdd61f1d7b1ab8663ac2cffb3ad475ef9602e80422807b636c63540d` | unchanged |
| `extension_5b/results/mi300x/logs/cont_moe_100m_ext16384_equal_tokens_m2.log` | `117b26152e7951d3236b716e24dbf24a2a8a82f82d9898ff95df203a31a00566` | unchanged |
| `extension_5b/results/mi300x/logs/cont_moe_100m_ext8192_equal_tokens_m4.log` | `efe7c3dbfb0a4b13a0f110894e18a04eb56efb352f7d37e36787a827da726916` | unchanged |
| `extension_5b/results/mi300x/logs/cont_nestor_100m_ext16384_equal_flops_new_m2.log` | `af5c4ddccdebbf238d4f36f49b2145047e7b78df20791b5dd95302cfc5ebe241` | unchanged |
| `extension_5b/results/mi300x/logs/cont_nestor_100m_ext16384_equal_tokens_m2.log` | `ce54fba2199612e18badde1f95e5b9daf141e04ce48cec6ed9e817c7c497bd62` | unchanged |
| `extension_5b/results/mi300x/logs/cont_nestor_100m_ext8192_equal_flops_new_m4.log` | `3f2f51d7369d204cf0a7e6c6b4cfdb2e133e23af67ad3b877a9095ff2f9d17cf` | unchanged |
| `extension_5b/results/mi300x/logs/cont_nestor_100m_ext8192_equal_tokens_m4.log` | `6bbc69ac62000ee6e134ee360678a09d504537ee910971e919e193399d49b171` | unchanged |
| `extension_5b/results/mi300x/logs/continual_driver.log` | `ac5139e18ba666042633d18776bdd1b932f082bc31b94d193a8ad4d507fe0e9b` | unchanged |
| `extension_5b/results/mi300x/logs/export_stage1.log` | `d2ab039a209a8f0427fa5b37aa44e4d4bef6f7e1121f1e2ac84f470e7a941aa0` | unchanged |
| `extension_5b/results/mi300x/logs/fetch_data_20261121_125549.log` | `8abc784245108790e3d426f9bbb060f1fe223200beecb4551562e139fd27793f` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_20261122_195344.log` | `0015aea710afa3a061d3de7f92927fe7ce74f7a1d2f46739d18e69df1e23073e` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_final_slim_val09.log` | `210eae06d8b2179b5cfd35264a0822d99f20a17162b0a3e7e75e7c14a1b72128` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_final_slim_val10.log` | `769ea83125c2d1598fbd9a4f5483968c68eb313f0fedf37b85821d8262df9449` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00001908_slim_val09.log` | `5ccd700642ca8dc5108cf4ccd40602a27da15cd469b85c91eaff46b3ce9922f7` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00001908_slim_val10.log` | `08b2be9f5da433d023c87bdef65d5ca3783fc8af66a14af8d70b402a7dd73c44` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00003816_slim_val09.log` | `5998b5a7a5682b76b4488eab24bf73813827cf01161dbebb4d8d28d7855784b0` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00003816_slim_val10.log` | `366cf2913879684dac5977677b5fcbcc82f0719bc4fa65557dafb821f6bb0bf4` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00007632_slim_val09.log` | `e2fa7183fd97093fd1f02e3a69c35ca5c4a554fcfcd53df4bfc56e14f186a58f` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00007632_slim_val10.log` | `ed6e72d6e1116aebc2a88c322d7425b3e5623fbab2fcf701d90ec8600ea48b59` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00011448_slim_val09.log` | `d74d34a1dceb7b270e33f4ee4f8227478572997eea9d5f6aed65a9f6a4dea576` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_moe_100m_lt5b_step00011448_slim_val10.log` | `3e2df27ecadd3c40cb372db731f5276e10afe55cae9ff6a9046ebfdff20813a4` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_final_slim_val09.log` | `fc90aea89f3aa64ff0867f38ec2d87288ab564a03beb05b912a7c472a0d20a92` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_final_slim_val10.log` | `da44171a99717f617fa18b13ecc53f30b3708dc6f96645abcc0ac1fb8db51b8a` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00001908_slim_val09.log` | `72e13735bd7a85e7b19079fa21c72ab57bb3f7ce05d4d50f848b3e12d2b76e96` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00001908_slim_val10.log` | `f26b210a35fb900d467013a26302ec4dedf251d01cb17a0c0ef05945ee5afde6` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00003816_slim_val09.log` | `b40712c10eefdef03d76effb96a71341fadac5b5c1d8dbd0f5393b6dab7e71ac` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00003816_slim_val10.log` | `a299e7837ae345c6579ff761e29d5caa0c621f3746f6002de95964b4fe358858` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00007632_slim_val09.log` | `6f5320957246903f066aa565ad3b240e4dbc5aa3cbe6c0dbc91d040f5f15346e` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00007632_slim_val10.log` | `98f934a8b03cd44bd94e13434612adde859466d77d8a8a7bc7617ed3d5db9f18` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00011448_slim_val09.log` | `70c5173c123f52b869ab3feb929c9a6f0eb7fdcb55352c98937adbe20587e3a1` | unchanged |
| `extension_5b/results/mi300x/logs/final_eval_nestor_100m_lt5b_step00011448_slim_val10.log` | `ffae1771ed5a47ed01b9e56f4563d667d0700cf8c2a17688a243b2c61e023bc1` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_final.csv` | `42c1059ff79bd4ea5d5fa49b14ba140b5e74bf6899a92c9cb73e285b3bce057d` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_stage0eq.csv` | `7dee6b912488ecfdde6343ee7320d64f18ee51633e07cb724a22fc58bf60deed` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_stage0tp.csv` | `56ba6c498962b5055bc5b6ba4512a87f95e8eb934ff88468f120a2855be74dfa` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_stage0tp_r1.csv` | `100bf35b211dcf5ccbfd773da0859583b0fdf04bc890598a0e599fe6241e5a37` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_stage1.csv` | `30e32af8e63af9ca907d02693ccade538eb67b0bbacfb398dfe2bc3502c294ae` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_stage2.csv` | `af0fb6c151ea209b64a88e1c0380273a7c3b6c176681794509f90878ecbdc966` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_stageC5b.csv` | `44232c7c261ddf0d0e94a075532422e6980dd3219db3cba450d022be0ad8cb7f` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_windows_longctx_c5b.csv` | `c96f46d6c700bddd77dff671ee3ec9f1845b87fd504a24b79fbe6afbf5f8e771` | unchanged |
| `extension_5b/results/mi300x/logs/gpu_monitor_windows_pre.csv` | `7f9033c66d0e8a737e11e562271505dbf617c2cf6a2e6cc47d8d8ea8588e9e43` | unchanged |
| `extension_5b/results/mi300x/logs/manifest_protected.log` | `d7b8b22e51542f3a9feb978cc143515a605624f1262d75db966ad302cc2be99d` | unchanged |
| `extension_5b/results/mi300x/logs/patches.log` | `31cf75c9991cff9078c0d4d7572d5a413a985482ecfb8081a80dbfcdd4ef808a` | unchanged |
| `extension_5b/results/mi300x/logs/postfinal.log` | `3bf222e99fa876bf0a0d8b3e93a8292e302ceafd7b9ca5ddcb8dc483742732bf` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_attention_dispatch.log` | `463eeeed2b2e0efe258361c533f8cce7b01ca48d5da7e8cb96d672ea693f79ae` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_attention_head_split.log` | `1eda06a450d84dc87870314c06577f767f714e0220b42c9945dce6b288d5c6a8` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_batched_router.log` | `d65bc8a2d50957a18d5b08b750d7cb112d01393b871d9e4c015dd9046605856f` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_capacity_bucketing.log` | `1af4aa9567ef99bfefae506132ba26417eda9ecb8904e18bda08e0192f1938b1` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_chunked_ce.log` | `1a825394a4d81f1bfe89225fbbc3dcb6b4e90580861e62a8215d817347a21311` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_column_slot_updates.log` | `3e37380ffb160ea4adb2b94c22948fad71398769956da18cd5f0e2963425281c` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_dense_tail_attention.log` | `1a1621905cba6ddcdd70d28378258c6d3c8b9e7397ae9cf15003883551dd2d9b` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_expert_pools.log` | `52c7d3c8fecc5d8cb685f38043b4123b6c261fd9b9ebdc4a8797b0e0113a682a` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_fused_head_ce.log` | `ac342b856bd75421bf6eb106af165973c526a258854c907e23347ab8532bc1b7` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_gathered_causal_flash.log` | `1dc892332187d1ba7b45e32a469e2c6713f6137f51ea401e8bad15dfde59326a` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_grouped_mm_fused_gate.log` | `aa3b7f316b5cbac37bf598d8f9beab53a6ef2ddded45c81fff8f8f2f5a217f04` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_native_stacked_banks.log` | `1e51a7becafddb51bca527532f1a45d721e195b7dbd065a37c676a57ae261c38` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_packed_column_attention.log` | `6b5afa53fe799570a2e2162d4aa58947b49c433909eb3dc0581e4ad22c872031` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_packed_varlen_layer.log` | `d5059aeb59f22e200f08b0a32e825d1770144d7b624c73fea56338418eab91e3` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_stacked_expert_banks.log` | `1d09d89a78bbae197eb064478828d2dca4f7ca854742a672fa6c42b83cf7f0a7` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_triton_expert_dispatch.log` | `0e5a63fb325a6d2ab8dcaaedc2fa6175590f7960e20e4174696c71d906cb0a14` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_triton_index_build.log` | `9152e1373996ea859921469937c1d3b9550b41d65b5c784e9e615e25e223d3d3` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_triton_packed_attn.log` | `91211f0f923f044e3e7efff0f5383ee7c928cdcde764a345eebc40ef165cb0f0` | unchanged |
| `extension_5b/results/mi300x/logs/probe/pytest_test_varlen_gathered.log` | `ef8c2b9aad5571db6d5aa1c9e9bfcb33f89e9474efed8b73dd2c59fceb42e4d5` | unchanged |
| `extension_5b/results/mi300x/logs/remeasure_concurrent.log` | `e331639bc9e8a0239162d3ac000820a006fed7715d3731b8abe22622184ae9a9` | unchanged |
| `extension_5b/results/mi300x/logs/selftest_windows.log` | `f943a19fd03a07a8cf750cc739f1c89e79c2b57b4f2b049a2a88c334e14c67b9` | unchanged |
| `extension_5b/results/mi300x/logs/setup_20261121_125133.log` | `df806a29285985692de5ad928e8211391c01980dc39d595b9aaae1a367921022` | unchanged |
| `extension_5b/results/mi300x/logs/sha256sums_postfinal.log` | `d2ea9a2fc6374f13aabc4b32f032066f6b2299699cba835a63d0a4d5e8f51753` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_equivalence_20261121_131223.log` | `c5bcbfee2c8e88a1eaff4755810e21626e8f5b75e04eb52253fd09ef46ccbc66` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_eval_moe_b1_val09_local_flags.log` | `e6e401733535d579ad029087a78837dbbde95174f97cdf8d64b74d4eb982c5c0` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_eval_moe_b1_val10_local_flags.log` | `dccdbac2181987b375b69ee20b4c51d163e28ecf4f211f2c90cd8b44a779a18e` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_eval_moe_b2_val09_local_flags.log` | `831cf77ffdb193c9f7d6f7584f449b0215eac6dd20bb77ad803846cd0c67614c` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_eval_moe_b2_val10_local_flags.log` | `42366b6b5e32a3dc00d133fce1130c39e28ff4b3852fcad42c5758d9c5dadb24` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_eval_nestor_val09_local_flags.log` | `3617b89e7c14325a8c2958e8743d353436975ce67e49f333b58fdb048a6cfc28` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_eval_nestor_val10_local_flags.log` | `ff0b974e41fd05d8bcc181ed2ea48f3a205ec85d00a4fdd32e1b384fdab531e5` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_throughput_20261121_140759.log` | `be9349a040c5cbd51e2ee967bf90e8b5dcadb86903a4e0da548178b809380833` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_trainpath_moe.log` | `09f5f9164b2c3431992dee653a2f0d8c2d206f64f80225c34ae7d0f50b37499d` | unchanged |
| `extension_5b/results/mi300x/logs/stage0_trainpath_nestor.log` | `6a4de63e0085672277ae9233283656de5849f9df7032d439e4289f8b95393b3f` | unchanged |
| `extension_5b/results/mi300x/logs/stage1_ctxext_20261121_145916.log` | `ca962aad291ff5b0290343d89b2703ba7c6e09d11fb8c8d68013d938b4289933` | unchanged |
| `extension_5b/results/mi300x/logs/stage1_moe.log` | `80def7ee76bc9fa83cb3752ec21f1905e5e64fdaa6784682184b4bacf6a750e2` | unchanged |
| `extension_5b/results/mi300x/logs/stage1_nestor.log` | `401e2f0d4820d3b68cff90a81041eaac7e446d4f0225cbb03ad9f9254044432d` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_driver_20261121_165603.log` | `bef5bcd755fb4c5b9894cab00f5ffc285ee4bb64f48f2e787c84b4c6888c559f` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_moe_guard.log` | `01b43d14f9d92e09d5775f598d0ec0293a7147112e39d7e6c20aeb325c24e854` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_moe_lt5b.log` | `7372c56f1fefb806a3afebe24e5358e632f10c28d3684541a30ec063484e937d` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_moe_lt5b.train.log` | `7372c56f1fefb806a3afebe24e5358e632f10c28d3684541a30ec063484e937d` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_nestor_guard.log` | `d7ce5e6ca6690fcb1c10bdc221fa5f5730e27ac68a43cb6a215f9458702ebd35` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_nestor_lt5b.log` | `c477b34e7a7ce1a6d41a9e3f8a923ce570aab147b3320a894009bdcd3de70898` | unchanged |
| `extension_5b/results/mi300x/logs/stage2_nestor_lt5b.train.log` | `c477b34e7a7ce1a6d41a9e3f8a923ce570aab147b3320a894009bdcd3de70898` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/cont_moe_100m_ext16384_equal_tokens_m2.log` | `e9ad95c1085c0c1f1a46d8af2c5841d18dc979c105daecbaeb17f907d185696c` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/cont_moe_100m_ext8192_equal_tokens_m4.log` | `ef618922b6e7cbdad4d8fa3c3722fd3f420fd78037bc5cd9864ea293cdc66bea` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/cont_nestor_100m_ext16384_equal_flops_new_m2.log` | `9064f966b1b64835f66189758f234cf27c76a4ddddacc8482dd458258a26d6b5` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/cont_nestor_100m_ext16384_equal_tokens_m2.log` | `f635a7f4e5b7c12c6bbb4f520bda496a38f3fa8f5c7c3af2e1ee6ac54fb3ebb9` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/cont_nestor_100m_ext8192_equal_flops_new_m4.log` | `5f229123dc6d613b21454da28716d910263fbc7ff443291705d57de296750d73` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/cont_nestor_100m_ext8192_equal_tokens_m4.log` | `298d8c225c98fbb9d475b28c9d3ba233fdc2c9243d4b0a810052550db10a0a18` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/continual_driver.log` | `1cb26e6690e9cbf8168337dd071f0f61dd8f7455f04fd11fcfc749d91e7c9758` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/stageC5b_20261122_231412.log` | `4da6e57226c763b4484e6df6bc81ee749ad8df6c13146da2f1427c8c618f9bfe` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/stageC5b_moe.log` | `0a16b601ff4255fdad34b2ce426d714e91a8b107e1577aa75b0b39abf19f61ed` | unchanged |
| `extension_5b/results/mi300x/logs/stageC5b/stageC5b_nestor.log` | `b00fb2b755c7862aca3fac1ecf3298de20889cac53b3c6a53fc8f25d0c4a0a1c` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge16384_train.bin_0.log` | `e70711e220e0a1e153f7dd6e1f5d0aac6af4a2c467b48f4b24b002d74c8fefe1` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge16384_train.bin_1.log` | `7d68e88083097490d36aa1db867d9fff1abc93ba3dcb95a864b096fd54edffd6` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge16384_train.bin_2.log` | `5be08a4544173efacf8184c38e8e1b77daf3629e9db7f421ad4184cc4bdc3199` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge16384_train.bin_3.log` | `006a7f4b5ca73f33f98e77610849bbf72e84c292261bb06a46226a09522f6907` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge16384_val.bin_0.log` | `78e59ed1359308f39645d7350b3d0b81f91e72834b5068d3b1dd463680e0337a` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge8192_train.bin_0.log` | `c22393f02253df7bb307a2658d14d72db595b1d4db3fea4a6acefa6fb50f5b08` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge8192_train.bin_1.log` | `09cf3a304c929373cfb1d6876f55634ad0febbd49c7c297cb9c776111ed7d606` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge8192_train.bin_2.log` | `4d11aa47880929daafd265a81ff77fb8fcde2f0b1dbef762c3953fd0510238b1` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge8192_train.bin_3.log` | `9bf10093cd477d638c5de4735dc650939692428cd286fbadeba8f228e0a6f4d5` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_longdoc_ge8192_val.bin_0.log` | `0bfc6f69338bd48489a20e1c28f429bef2b5f59878b5c62e22f95952178b50a6` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_0.log` | `7510ecdda104132fdf4381ff5546a557dead507e32c3decde715cfdb543c44e2` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_1.log` | `e7e7ed7a95aca5cad23ef18e933d47ea0eb44d32e7552b63a39284acd51c7fec` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_10.log` | `af819cdb2622edce0241857de960924bbda6b88c632f12ccf9a7a0c4203c45df` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_11.log` | `79b98490c15a9564cb89e850be35b3cc15979a43f5275c1d94df40885f9669bd` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_2.log` | `003f39380f27dc0dd6fa84d2c7ab4df8c94ffe0f2269201a1706ff19897cd4d4` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_3.log` | `8d7c97a0c5b8a97c4a87f985f480d28c7ecf521ab10efa9a748aacac6b1fc4bc` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_4.log` | `191306efdda1f4a755f93dc0a2c4c626832280b87f728d6c1a096b15bf39a39d` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_5.log` | `b3c9e4e4df0f8db97fa423d65c76fdfe41b369596b01d74199b94a14e28f2699` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_6.log` | `b323c8b0e1bf4e20f0f57d6c7c7ea7cc61e49bcf328eba256e5772a5db478a7d` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_7.log` | `91c9d9de48b62e59ac66062695dc987e3532bea46e39d5d00c39acf46b083d5f` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_8.log` | `64dc8878c3b93b1d53e2614b258eb9a645e838bda44068328d955d54cfe04c31` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train16.bin_9.log` | `84c0d8fb7a96b06ac45c028ff389da3cd98adedf1eaa752d9412ff08aaca0b5d` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_0.log` | `bfdf00494a43bdd2a52655700a7fe22deb1703c2aa55da663ef60b1239b6edbc` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_1.log` | `08c2dfde97a84edb36b386092e4abe1b1ebf3fb35b24304cbf26d1dffc639c42` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_10.log` | `fc4dddf2c13a8fed3c1c26b113faabfacfe2db8ee506d0fc880696acaaa09e59` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_11.log` | `55cb8f0da9e36be7e262572d9a8e03e9312b830386f87a84c1652afb2013fd3c` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_2.log` | `34790dc0de343413680b8d9943c9a91e85acec1843998fb69f8736ae8b951242` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_3.log` | `00910a4ba94d0e037e3e3407ac1c4221e1605f53da0b6a2ea2bba4b07aa820fd` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_4.log` | `a644dca17d2d191d616812d2cdbe8bf2d59fcbd7cd1c202e96e53d096920046d` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_5.log` | `36846fe3cf691533641072f7555ab301f54307d9444d4bff9981d630642d3636` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_6.log` | `92b902dac44488c1d6855ed479e68e72c8f76346ef2e0447bff0ba6e2f643ad8` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_7.log` | `17b61fce8705cc169fd682ef1f9840244b03660c39362c566f66e469c4bd21ae` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_8.log` | `a7c8d87d70bba6c15cc976fe2ecbad953e200a0297a1c6b0b5f87a9115f3df42` | unchanged |
| `extension_5b/results/mi300x/logs/tok_dclm_train_g01_000_046.bin_9.log` | `edec1d7081a86330e73d2b75abdf6b1ea2194ef1a635d36814e4343c9aedb22c` | unchanged |
| `extension_5b/results/mi300x/logs/tp_con_moe.log` | `b9aecea93318173bb8ba70112c63fa58cbc5b0f704b1122c03885208c3079c7c` | unchanged |
| `extension_5b/results/mi300x/logs/tp_con_moe_r1.log` | `57eaef33ee3bc5c322c8b08181fd2a62013c25a45043c35cc5ac758cd18d924c` | unchanged |
| `extension_5b/results/mi300x/logs/tp_con_nestor.log` | `85dcb7b72fe3b23c658b62161be65c9dfa1c4992c4b5b3c35d6846f9be207f6f` | unchanged |
| `extension_5b/results/mi300x/logs/tp_con_nestor_r1.log` | `f1553a227d8d7926ca778ad7e0488812fb3bcf448d7aa705bdfd1529d4055db8` | unchanged |
| `extension_5b/results/mi300x/logs/tp_moe_m16.log` | `ba59ffe0e2589d0aacd73d32ee5bf04647281055a331619da94ac44221914ac1` | unchanged |
| `extension_5b/results/mi300x/logs/tp_moe_m8.log` | `1d9c2d368b65ca67f83d850ca266bb969e8ab804aed8595e0fba7446f51f2c47` | unchanged |
| `extension_5b/results/mi300x/logs/tp_nestor_m16_v0.log` | `8c1133b131085c5cd6d1b650159d95d3328011ed34a99b593fc177c096cfd1cc` | unchanged |
| `extension_5b/results/mi300x/logs/tp_nestor_m8_v0.log` | `defb0b4926a4bd8b83e4e8113068dfa99ae6cc3ff422cb0fcb497bfadaf004f1` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_c5b__moe_100m_lt5b_ext16384_equal_tokens_m2_final_slim.log` | `b0587b5a7438e29c5261dcff1f000e3ddc03860de9f0371687c8603e79f10285` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_c5b__moe_100m_lt5b_ext8192_equal_tokens_m4_final_slim.log` | `e10d7882698ceaefc889457e07124c9f877702207ef92c3877ecabdbf6b95060` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_c5b__nestor_100m_lt5b_ext16384_equal_flops_new_m2_final_slim.log` | `f8abb29e9c2a7ca669deea04e7d96febfcf1313bc41e9a076a8b21368d89cca5` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_c5b__nestor_100m_lt5b_ext16384_equal_tokens_m2_final_slim.log` | `055d9150374f40fcf2b1c001c1cb439e9e5852a85be9f01f460ee1d70142abf5` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_c5b__nestor_100m_lt5b_ext8192_equal_flops_new_m4_final_slim.log` | `dd60d6b0e5c93d40b0dfc76f6952c6fd02fb5bd13bfe5b973f6fe045bb3a599d` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_c5b__nestor_100m_lt5b_ext8192_equal_tokens_m4_final_slim.log` | `71f16f01bad5afe914b32c015e41d899fb5f7a52383088ed8a3c2a59aaf492eb` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_stage1__moe_100m_ext16384_equal_tokens_m2_final_slim.log` | `68845ebaf04c01eec2b1c42f2f642f81defd5b35715a395abeac476cd76bfc13` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_stage1__moe_100m_ext8192_equal_tokens_m4_final_slim.log` | `5bc3a06ed54e38b7ae22ddf4c65add9badf2fa3b097d57fefdf1e6eb8ff6c9f0` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_stage1__nestor_100m_ext16384_equal_flops_new_m2_final_slim.log` | `751635663d66e480d8ff81b146b7729e4e4e0e7e3117edaac5e14e080c589e10` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_stage1__nestor_100m_ext16384_equal_tokens_m2_final_slim.log` | `ecd799f4d9614b6b1ac42caeaeaac754f6c128fa611781c2cb9d5eb6e5a80d3b` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_stage1__nestor_100m_ext8192_equal_flops_new_m4_final_slim.log` | `1683916d186b77365dd3f5e290509db3a69304d7413ea01afede4b1d462284f8` | unchanged |
| `extension_5b/results/mi300x/logs/windows/longctx_stage1__nestor_100m_ext8192_equal_tokens_m4_final_slim.log` | `8fdbc09042514a2b86d2d4b8d61878f3ce7ea8573f4a5b0fa4e6f86e33fc74bb` | unchanged |
| `extension_5b/results/mi300x/logs/windows/run_windows_longctx_c5b_20261123_010822.log` | `cb8374ac6faba96337d02885f6d413292355b35423e08939a71a924be75631d7` | unchanged |
| `extension_5b/results/mi300x/logs/windows/run_windows_pre_20261122_222446.log` | `85b106f8da75f114a4b386c1faf60a5892eefd7be4b852911eafcd63f7629b94` | unchanged |
| `extension_5b/results/mi300x/logs/windows/selftest_ec_long.log` | `659e6f59def540227d1d32eab914fda120c7400549c5167d9b8e4b2371a89aba` | unchanged |
| `extension_5b/results/mi300x/logs/windows/selftest_ec_moe.log` | `90e03f53adc6313cd05d1b5389133d0b90060dd8c40b8b366249d517f68b763a` | unchanged |
| `extension_5b/results/mi300x/logs/windows/selftest_ec_nestor.log` | `cda0a14214583bae7b428ec307e46a35ec51673b9901dfd1b13423920f576afe` | unchanged |
| `extension_5b/results/mi300x/logs/windows/selftest_ew_long.log` | `d716fc17e0d3d2782c68111299464eb4836c902c74254dccf2ed925973e7923a` | unchanged |
| `extension_5b/results/mi300x/logs/windows/selftest_ew_moe.log` | `7ab32db65b01a3f8b441c1e238a70236439337840238668987ec0c8b73df9e34` | unchanged |
| `extension_5b/results/mi300x/logs/windows/selftest_ew_nestor.log` | `1af7d0d0b507c81d907be4ae5a342959e61107654f974361f4d160a3d34c64e2` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_final_slim__val09.log` | `837ce641a65230bbcf95a13d1e99574b0575c95569a51f027c2c540d2d5c9860` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_final_slim__val10.log` | `770e687c1e7ea5fbd935683c5ec9d1ec4e59edc122447d71c605fbe59de0eb20` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00001908_slim__val09.log` | `500361b99a076c17407a3656bc082ce9fa2640b2bdb8dc0fec132ce728c9905b` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00001908_slim__val10.log` | `5fac8465b853fca4a1cfb25e75ef779d25e997cecb6f4c991dc271c88740e6da` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00003816_slim__val09.log` | `e734cc0e64689dee7c91ce73b2ed0222040ede196929617140509c98863c40b6` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00003816_slim__val10.log` | `72bfba69d56406551dbdd042af42ae0a2fd9180c2299c911c7e2e184375e091a` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00007632_slim__val09.log` | `70346e70d314c267eabbec34688265f62f3c85735f377c7156f06abaa0b19620` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00007632_slim__val10.log` | `60cc9643b91ebed94cef0325fa73160df89765e62c7455c71c1b12172c8fbcd6` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00011448_slim__val09.log` | `338ec1cba7d718746f999db93c9db522ecec259add57d38d6babb494749c23fb` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__moe_100m_lt5b_step00011448_slim__val10.log` | `c16d3db65c5db76f48c9561953253c2258353b9ab1e9edf6c6ebed64025f222a` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_final_slim__val09.log` | `88f3952e95be0beb83c9f6f05828ea7048224d79fa840d87dcac94aa8cce6133` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_final_slim__val10.log` | `2b7bcf0980d13d03e1ab5513fbdbea3b0e4d7cc0171fd6305a0b953feff7e44d` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00001908_slim__val09.log` | `f575dbf736a604bff5ebb90c15296660667cd84a888b551b7410e85ec5ba66a1` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00001908_slim__val10.log` | `a1ff1c5006e82ebfd8f305709d829dcead990240eadca51ea7de7ed5a87aa588` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00003816_slim__val09.log` | `8024842c1e3e2eec521cfc49821b675d758f55d9235ecbd1ca8e9a390756cb04` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00003816_slim__val10.log` | `0921f8953f29ae8150d84484774d68b0610cd2e9f3a12417e2c306b52959811a` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00007632_slim__val09.log` | `2df289e40842c644a131b75fee2127a960f595a3e7b8dd17cd4500ae97beafaa` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00007632_slim__val10.log` | `136b5dabfa1c9ef7db8cd163323e4bbc77ef8d6c20c322137c5748d5a2e234ff` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00011448_slim__val09.log` | `fd6cc21f22c557e8f3a9d67a3f5353b501ebe6c1242c34e4c3dc3b0831650e54` | unchanged |
| `extension_5b/results/mi300x/logs/windows/stage2__nestor_100m_lt5b_step00011448_slim__val10.log` | `cef283600c97b0b1d201911453c25048f907792fc80ef3c76b83918fb0da5510` | unchanged |
| `extension_5b/results/mi300x/moe_trainpath.json` | `110f31df5efd32c7f3f8c749696a5b0a8bcb53d5e8578133c0a7e72a64969972` | unchanged |
| `extension_5b/results/mi300x/nestor_trainpath.json` | `8f0319710eb8fc7e54506b8f756ee3833e1b29a071b4ef9e7ecfa5d6910832a0` | unchanged |
| `extension_5b/results/mi300x/pip_freeze.txt` | `0712f0bc6717a68b21617a5cd97ba21cb1600d0c964a0c6abbfa8c9183b3bb32` | unchanged |
| `extension_5b/results/mi300x/probe.json` | `ae9c506e6e7ba47f7997f5cd8a79451ad93ca4a98711aaddb2e426521f41f9c2` | unchanged |
| `extension_5b/results/mi300x/raw_manifest_g01_00_15.json` | `24d5348e64bcd2057db0f4a9bf3a8102939070f0b86a2e15b19afcb3d5c8f3f9` | unchanged |
| `extension_5b/results/mi300x/raw_manifest_g01_16_46.json` | `c00ef69c9ca174721984f5b71d3906c3a8314562d7b3609e5e947db62a736f65` | unchanged |
| `extension_5b/results/mi300x/raw_manifest_longctx.json` | `640b0b031f722105bb5f1f48349d317060c00e36e5f116368b98d9f8345e9e6d` | unchanged |
| `extension_5b/results/mi300x/raw_plan_g01_16_79.json` | `9f4f86260f9bb1683c95627d5ec4209de712ad535b886ad40fa73d217afd51fd` | unchanged |
| `extension_5b/results/mi300x/stage0_equivalence.json` | `c93de7437ff3fefb0e584f35ed5898cf09ea7c1a059c62626e755bb260dca907` | unchanged |
| `extension_5b/results/mi300x/stage0_throughput.json` | `b2340923cd770d200f030d1082f62e4fabae6c5de3df4d5775797595168597db` | unchanged |
| `extension_5b/results/mi300x/stage2_decision.json` | `132f60cc48dfcc47969373b3001107678d19c832e5f3d6bd84b9b6d4e870b9bb` | unchanged |
| `extension_5b/results/mi300x/stage2_moe_status.json` | `255326e87f8ed157630ad60a1c8df7bb839b725248e9e6f6e281ebe0333ff277` | unchanged |
| `extension_5b/results/mi300x/stage2_nestor_status.json` | `ace551476d169f92fb38a4998c180fb9a6da843ee82b84b11740073c69da3df6` | unchanged |
| `extension_5b/results/mi300x/stage2_status.json` | `c95bd6f74cda90dd9fd49844f3cb9f0b64e492a93fd6ed9e284e1c8f07344953` | unchanged |
| `extension_5b/results/mi300x/stageC5b_checks/SHA256SUMS_before_postfinal` | `d84cdbb65e02eb181869b8655acb1594ad0d92f8dc59f10ddf5984dc93d13dcf` | unchanged |
| `extension_5b/results/mi300x/stageC5b_checks/protected_after.json` | `be40d00ecbed9f5c0f65b97c3d11753d8d005a226d728cdec9f5657663c121cb` | unchanged |
| `extension_5b/results/mi300x/stageC5b_checks/protected_before.json` | `985b94d7e8a32226f6bb5adfd50b8037b3a5a001e6222a3faac318525bd5ebdb` | unchanged |
| `extension_5b/results/mi300x/stageC5b_checks/protected_compare_before_after.json` | `08053ae6d90af676335856dc1692bf06f3afc4add22fd892f04b7394f3cd31b2` | unchanged |
| `extension_5b/results/mi300x/stageC5b_mi300x_moe.jsonl` | `f8f809aa9407ff456da5519226f2d18dbe2658c6207f5dc260f94e1558d6fd4b` | unchanged |
| `extension_5b/results/mi300x/stageC5b_mi300x_moe_chunked.jsonl` | `a2556f41faae2ab5155138446cf5bc21b8d8dcd9ad708e8e4c21b802c0e1fa41` | unchanged |
| `extension_5b/results/mi300x/stageC5b_mi300x_nestor.jsonl` | `7a033b5b9de456e6330171b6bb87af682a385a70ceea2bce7418e4de1d0e85ce` | unchanged |
| `extension_5b/results/mi300x/stageC5b_mi300x_nestor_chunked.jsonl` | `bd9aaa18e1ff6b995dcd41ccd02093ab40ec6e6e00c6e82462dd183f3acccc37` | unchanged |
| `extension_5b/results/mi300x/stageC_mi300x_moe.jsonl` | `222338fc1be41d653925403a4e85699d700d5272f40f630a40b0d073389d73c9` | unchanged |
| `extension_5b/results/mi300x/stageC_mi300x_moe_chunked.jsonl` | `597758bb2fccb68d91b4321a9c0f42fff27cba41395c9cf5514c24c2209f217f` | unchanged |
| `extension_5b/results/mi300x/stageC_mi300x_nestor.jsonl` | `faff9d9661d1b076527a4d4ab4af5b5c3e6e9ee97438b213be6ffd242af1f2c2` | unchanged |
| `extension_5b/results/mi300x/stageC_mi300x_nestor_chunked.jsonl` | `6f43910a3b7988b739beac45fcfa82752291edc7bea1d1d4e6879302c5af5ea2` | unchanged |
| `extension_5b/results/mi300x/summary_mi300x.json` | `3fdf55a4b8251ec0913b11500d11b6bf75be7f468bd52c2dfa0545cba1cf42a8` | unchanged |
| `extension_5b/results/mi300x/summary_mi300x.md` | `1a3482d3f1152220b85e06d3c7a84939e970011acd2a02dd5ba1b7e36fb432a7` | unchanged |
| `extension_5b/results/mi300x/throughput/con_moe.json` | `38de998513335bcf7cc97eb989c6ba3f969c2f50dde8f4a44eee204bf604a1f0` | unchanged |
| `extension_5b/results/mi300x/throughput/con_nestor.json` | `16ad0cc0dd80bd6036a3a07ff9f333c905b67c81bcc9292ff8bd533b55bb566e` | unchanged |
| `extension_5b/results/mi300x/throughput/moe_m16.json` | `0aa5a84d9d7d9df1a1c90ea992c08a4a1df167d7a5a663dba206f2e76a12c525` | unchanged |
| `extension_5b/results/mi300x/throughput/moe_m8.json` | `3b8a0dc5b84ebee678bbc26b947f9d75f88bf0d019494f521367edcdce6b94d7` | unchanged |
| `extension_5b/results/mi300x/throughput/nestor_m16_v0.json` | `acb775934ed327d2b57298edb61abcc6c1cbbdfffe9e38fef1b477516a1f8948` | unchanged |
| `extension_5b/results/mi300x/throughput/nestor_m8_v0.json` | `3179867c805c8f0bc8444226b5b213c83978832a7bec1287987b340fba32406d` | unchanged |
| `extension_5b/results/mi300x/throughput_superseded/con_moe_r0_no_overlap.json` | `518b79a91aa366422f3aaf368d0e605e5b4f93f06687a1a37d6828beea4fea0f` | unchanged |
| `extension_5b/results/mi300x/throughput_superseded/con_moe_r1_raw.json` | `0a01e967f51889496bb71989e2ff320b48bce639ebee7a664c93d9d096bc64ee` | unchanged |
| `extension_5b/results/mi300x/throughput_superseded/con_nestor_r0_no_overlap.json` | `091ad747ccc68cd7fd207d0c43c1cef51df4eb591834cb3eda6c62df154cf709` | unchanged |
| `extension_5b/results/mi300x/throughput_superseded/con_nestor_r1_raw.json` | `056c79fc8f6ab5750889cd3aeef4bb06651fb7db601e07f825c864a0ded79a5b` | unchanged |
| `extension_5b/results/mi300x/throughput_superseded/stage0_throughput_r0.json` | `dba85f042a0c45f1baf42bce92ab6f60c15b81f4135b0bd9f76026a29481d5eb` | unchanged |
| `extension_5b/results/mi300x/throughput_superseded/stage2_decision_r0.json` | `e36a8772975f2c9e6f6e66798aba414ee26b5367694211354d01e15856d16d14` | unchanged |
| `extension_5b/results/mi300x/torch_version.txt` | `c49b5f8148172581797f87af5f76eca8cd4b8ae3a0a5e473aea28f47e8bcfbf6` | unchanged |
| `extension_5b/results/mi300x/upload_check.txt` | `1aa3d835087c7cc0e42f147a6e91f5bb8de6662991f7bbd7a0c97600a8e5e6ac` | unchanged |
| `extension_5b/results/mi300x/windows/acceptance_longctx_c5b.json` | `a34a2655df375498665c26c9757e21c958b109d3a0beb042bce81e88af4f04b0` | unchanged |
| `extension_5b/results/mi300x/windows/acceptance_longctx_stage1.json` | `5dbb236beb594be2e8a5314c7124baa8b6a37578a46ba3c7ec6b94dd3c032f87` | unchanged |
| `extension_5b/results/mi300x/windows/acceptance_stage2.json` | `26c73085d5c3393c3fd5ce4a21201a373c8b365df15696ddd64e3911f3bef943` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_c5b__moe_100m_lt5b_ext16384_equal_tokens_m2_final_slim.json` | `22bf1c31e653a15d74c2617b39dbb27ac9ff66aec15b8438e2d9d23c6bb7f6b6` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_c5b__moe_100m_lt5b_ext8192_equal_tokens_m4_final_slim.json` | `92f8b7c3c99eeae5eef5374753bbca631ec8c7f53bc506871d84393c5aa3ba42` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_c5b__nestor_100m_lt5b_ext16384_equal_flops_new_m2_final_slim.json` | `050a94c6853e711689d67bfa32ade2dd8bde89fbe2cea3e5f3abc1c4a39620b2` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_c5b__nestor_100m_lt5b_ext16384_equal_tokens_m2_final_slim.json` | `d4d3caeef2244accb7bab30f7be16cef58642f34850dfc8b122596a2d9fd7dcd` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_c5b__nestor_100m_lt5b_ext8192_equal_flops_new_m4_final_slim.json` | `a50663cfde02479c7f1b63818226474d674b79f282d300b873f1cce9e177fe4d` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_c5b__nestor_100m_lt5b_ext8192_equal_tokens_m4_final_slim.json` | `7a7b8289740d4c1a4ee3a022840b7072b6be0080dd417ba17a6941fd993a457f` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_stage1__moe_100m_ext16384_equal_tokens_m2_final_slim.json` | `9b93e33012212daa6b9ad1510eba257413a9d940feaa8203a0d3084dc701eea1` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_stage1__moe_100m_ext8192_equal_tokens_m4_final_slim.json` | `f7677d6da7f97bc5c2e88e6bbc130f5ebbd8f88c900117bceca7c4236bfd7110` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_stage1__nestor_100m_ext16384_equal_flops_new_m2_final_slim.json` | `5b4e0129807040fb8258e949c6161072302a2a33403f5fc69a333c182e9c26cb` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_stage1__nestor_100m_ext16384_equal_tokens_m2_final_slim.json` | `b3b5bbc453f6519810f70e9c868a2a209f5985fc81ae236a6feddb576e7226a5` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_stage1__nestor_100m_ext8192_equal_flops_new_m4_final_slim.json` | `1a1478e6e541e44c656160586da1f6db9f72e4514574698de61f2086c3366366` | unchanged |
| `extension_5b/results/mi300x/windows/parts/longctx_stage1__nestor_100m_ext8192_equal_tokens_m4_final_slim.json` | `54ae972cdd2ad7b0a253239c6e87d2b0692dff8fc0c46d498c1b0140890041db` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_final_slim__val09.json` | `71ecdb621cb9bcd8b56ab190640f76917268325a4c5067e57289aa9716d8a3a9` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_final_slim__val10.json` | `ed00a00a265c6dda888f764f8287b15667f04f0540c55797ba27b154ceaaa7ed` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00001908_slim__val09.json` | `2dffb46939acb8b642ce224fc1190814bc6338b11774bc1c5d1cfa62aa0e7264` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00001908_slim__val10.json` | `c8163c0874889708a85ffd889adb9815613eddc68077b112b7098c8fb97757cd` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00003816_slim__val09.json` | `48a45f6c20e3abec46be8cf4dce8b6a824824ebf951d6323d82f937ece654929` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00003816_slim__val10.json` | `809f8524b62fd8f61e4c37b59469c81beb4fae3358d1c60e24bb838beaf30bba` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00007632_slim__val09.json` | `f7489231e27dc3f1126894df55aab20b8ea5985c44d3ce0ebdbff23a2040bf9c` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00007632_slim__val10.json` | `4c9dd96b3cdc0b65b9dc9ee293c254db5134f8abf0640464247dedf4ebaae3f9` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00011448_slim__val09.json` | `c7261a31f8496af22fa41a25cd9898f028e2e0529ae41c2f6de0f4233bb2dbf1` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__moe_100m_lt5b_step00011448_slim__val10.json` | `7b432e709e2ab1e7198961bf1609009f1f3fbfae0ff27117ad217c9861883c92` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_final_slim__val09.json` | `91b65e60a7d2f2f4b6c965e9f34df45340b7f7e3d9490349bc4a4d24ca68b540` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_final_slim__val10.json` | `1691403337e2bb30342b5038782c5b082a7388e394e63d71eecf5922a5ec67f4` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00001908_slim__val09.json` | `b77faaa20583e56ef27cb3a8c1d7f67c6f0a9ad470049f94c417176cd54056eb` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00001908_slim__val10.json` | `77223f7fa017e07ab46c7de9364c1ee2ca68b42d960ad29fb7da73cd050601ea` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00003816_slim__val09.json` | `729f8e1a303e6226da559981309be0c23224c271dcf610558cadbcf82c57202f` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00003816_slim__val10.json` | `fa31805f44c0b52a96c46ad317674f857a99802656c62e007514e807128d5d3c` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00007632_slim__val09.json` | `2395679b314b654cf5cfc9e04e566e5cac8c760b4b1f4f2261eb0d5f5a490b70` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00007632_slim__val10.json` | `80c86cbf866c91b90d18f5bede3c5d7a71578913685024aa705bb7614e5f440b` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00011448_slim__val09.json` | `1f61a45d9afa67ededa372e7226ce5f97a50be2a999f658d8300ef40512c39a8` | unchanged |
| `extension_5b/results/mi300x/windows/parts/stage2__nestor_100m_lt5b_step00011448_slim__val10.json` | `fe29e9d9bddb623b8cae2014929e0ed081685f8422cd7ba5786368cdf5d243c3` | unchanged |
| `extension_5b/results/mi300x/windows/selftest/moe_ext8192_3docs.json` | `eb05e43cfa59d1cbb2f57c4e309777c013fa4d1e7b47b0dde01f0ab328a4c8e3` | unchanged |
| `extension_5b/results/mi300x/windows/selftest/moe_final_val10_10win.json` | `d4242c319016e8301a86b402cbb37f1c86ede4bdf576333aae4dfc15719bb7c9` | unchanged |
| `extension_5b/results/mi300x/windows/selftest/nestor_final_val10_10win.json` | `078902fc184563bf18fa07a29109cf94dd121bbbecf333885f284f11092de80a` | unchanged |
| `extension_5b/results/mi300x/windows/windows_longctx_c5b.jsonl` | `df244dc1849225b5b9659cb4639b282dfdc2d0cca4e9ab85eabc0cfa317aabbe` | unchanged |
| `extension_5b/results/mi300x/windows/windows_longctx_stage1.jsonl` | `9679110347d56fe3bb8801d38e849c6400621e21a9ece3bea864580723cbf3f3` | unchanged |
| `extension_5b/results/mi300x/windows/windows_stage2.jsonl` | `bd7ed3b13da5498cf856b18a388e0600ff3926864600bdaf81c0240e2f93154a` | unchanged |
| `extension_5b/results/mi300x_extension_data.json` | `08c412ce7facd37f0b70cc5519c64a3994503b00491eb08ce60ef8efae5cd5fb` | regenerated |
| `extension_5b/results/stageB5b/stageB5b_comparison.csv` | `440075cb5f1a89010e147ccd04166524f3943aa7aca6d6c4e6ec214d5e624740` | unchanged |
| `extension_5b/results/stageB5b/stageB5b_comparison.md` | `4971ef07754655a1e262c4349d76063c9fb45f053ebc9bca9f1bd75baa042818` | unchanged |
| `extension_5b/results/stageB5b/stageB5b_continual.jsonl` | `43a64f66bd4cc9c423ff91f434aafa7f12200e111e077b0e4fc6d324f5f23ab1` | cleaned copy |
| `extension_5b/results/stageB5b/stageB5b_summary.json` | `30fd82cc5ed42694ac4c053db9c7d25d36368a8fad0e45248dfc6792d4060c12` | unchanged |
| `extension_5b/results/stageB5b/stageB5b_window_ci.json` | `794aeeee857275adf74aa456875001c54997d7a2239da2db33533da9645ab1aa` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_algstack/DONE` | `5143f7f24271ad4b67f42c3ff42bb79527f0bb3a2c5811575144869a7c12d80d` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_algstack/ckpt__algstack.npz` | `246a1dff459a0b01f5742c8c3b0047bc4bec9a7b4bfeb6560305855c2e01611a` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_algstack/ckpt__dclm09.npz` | `e3ce58ca4d289e135b7cd43a69f03617c06f6e4d043814e7bd1691115a8e81b2` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_algstack/summary.json` | `30a43e710973c65c650b11e2f1fd4694fc10b858e0948772ee50642b1c3da6d8` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_fw2de/DONE` | `65d99d58188452ff5ffb86e7cc51374d9a313b3c791f411281955995bc3c71fb` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_fw2de/ckpt__dclm09.npz` | `b3cd71ec3a6b3cc97bdefffc1b36feb7c9b8decfe8be9ade8d0feddd2bf89ddb` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_fw2de/ckpt__fw2de.npz` | `48f763892462641a9e9f84c7d78e29b709b383646098c30e1fd1bbbe89e3b4fd` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_fw2de/summary.json` | `48ad4e21ad096b048ae290d7ab207f037f823435656fba9a5d9a544f6a3ecc30` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_owm/DONE` | `048cff0ae65f56cfb7a715cec0837ff5b214c3d29d918026683c74897d067bcc` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_owm/ckpt__dclm09.npz` | `b1d45256b980f04c852763de7e9b77832c37e9433be5d89dbd75223fd49621bd` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_owm/ckpt__owm.npz` | `d4ca55157a1e816c5f20baf0ec1e6d630bc4c766834ceffa19e84bc4e080f7c2` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_owm/summary.json` | `0898161f5f4ffc55aa9ea4a41eb19f02b1c0f5d93a34f2ab2aee783956cf2130` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_pg19/DONE` | `48f66dc053b758754d41cd25b7b02602b111947f71a6fdf2b805378ed4a5a7d0` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_pg19/ckpt__dclm09.npz` | `5d11cdb52a0ea3274c97473881f99a08c89ddb1cc4559b2df64b2b9e8f53a2f2` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_pg19/ckpt__pg19.npz` | `2f491909a07ae26bbfde8af99f7bdd25045d8c3409392ce68e053aa7e09349e8` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/adapt_pg19/summary.json` | `ea81c32b06ce01ad7d13a06fe69e23d369fa42349ec3549fd7517844e21f8c06` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/DONE` | `548443fe4d621decca583d3ed27371d6e86757797af772aba3cf4683c019078f` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/ckpt__algstack.npz` | `9c43106cfe61a06735c60a873e6347e19bc65f381deecb8795e81d5b0fb52848` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/ckpt__dclm09.npz` | `e6a92356fcc7c204d95933a48563728eaa13d91fdf105da69a8dad7b7b7a92f8` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/ckpt__fw2de.npz` | `65c0df7c8a0436126b38de9a8b4eb031e9f4f1df77a8b227ad49f7516cba620c` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/ckpt__owm.npz` | `d30044d2c6def842dbc92e80a88b509c47ff6112a32fbc0066a255977bbf4a47` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/ckpt__pg19.npz` | `1b036234ed96260a3a0e6fe23bff8241240e3fbb35c58ab5af79f2e8b7c5c475` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/moe_100m/base/summary.json` | `f372946e1d6f7833ddced41bc12062c68239f984848e49cbbae5ce9ab41e56c0` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_algstack/DONE` | `4c33bf355d8774f33eefbb7d018b61e1640b90cea81fa6583d6d3a95a3b360c6` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_algstack/ckpt__algstack.npz` | `fff497342a5e64b8ddc0ccd77cdaaed51134e43530cb447526f8129a93a28942` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_algstack/ckpt__dclm09.npz` | `1b70c7b8e40d20375ac620dde909a3f856347d2e70d4a1311600fb9baedcbf63` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_algstack/summary.json` | `d195fb12e1624fea2cef7d94d23d4afcc5fe74f0ff48894be8eab1d38021d668` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_fw2de/DONE` | `9a686d423004e5e722ba0ad306f564520667dd744527a93988d9c07ba5efc165` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_fw2de/ckpt__dclm09.npz` | `3e1ad2eb2f29972d00079a9d1c4c291d8a2287aef9e0b6ec7075a8004faef3ed` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_fw2de/ckpt__fw2de.npz` | `57d298a2128ea5a7f342f45c48fd7bca12f76b0c733af8267173fbd564a985ac` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_fw2de/summary.json` | `19f204732cd4dfb6f26e960a69ba301c15bbde8aefd92a5a93d7b5c4d71ae152` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_owm/DONE` | `10f50d5325a3b5aadc68e5315b968412ff7348d5140f243c916030b27260497d` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_owm/ckpt__dclm09.npz` | `3f8c729fff6d994bf85d4771e75f595282242fd1e92160b0798fdc7ea054eb62` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_owm/ckpt__owm.npz` | `594ef75605973f64c1f676006fb516a87bf678404079f5982d8c9fafbe534a54` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_owm/summary.json` | `9970f166ce039196ba4a096870f9b867647095bde9f93fe6cd3ce6c545ccd284` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_pg19/DONE` | `68eb56ca4bd0abfe33d155cd4906291f38c810829441cf590adb5d5274209c74` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_pg19/ckpt__dclm09.npz` | `b94b9dc12e0bf241415ccc4c684e3fe3c5fcb635a366b36517083d204fddcdd1` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_pg19/ckpt__pg19.npz` | `580bf68b142ec8cd3f156b05088565da04eb075c0a8a64a4fa4657af99cccb30` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/adapt_pg19/summary.json` | `bb09c970a5acfd276b4f04889f1cd888e5180d61eb21e510c77e6f8c1622e7cd` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/DONE` | `b0212a794d6e6642542c9cfddd0cf3a14e6f9d78110214a7e450947696ab9873` | cleaned copy |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/ckpt__algstack.npz` | `cdc7407d7f8a268f2e3c11ce842ec06ebb1017592702aa0b4b7ac270ecebafdb` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/ckpt__dclm09.npz` | `c78f5981519f06dd4bc9e220342fb41c3e8e776b0c8a752f264e4910a7480218` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/ckpt__fw2de.npz` | `cc04ff8d27c4e0b75cd675d39b4c52b5ea234065ef799c971ff844d39d8c0407` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/ckpt__owm.npz` | `608ccba3993d72fd03d6726bfbf35e646e29e1d8ffc66b5b7019cf3a4defb02b` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/ckpt__pg19.npz` | `5978aefaf52ceb180ea1975e54edfe43f1a5eb02b09669b06e7f10ae583cf09c` | unchanged |
| `extension_5b/results/stageB5b/stageB_windows/nestor_100m/base/summary.json` | `b6c8524e2e0af8995dc814121b0c2860ad3bc5aad128ef84eb1759547d02a359` | cleaned copy |
