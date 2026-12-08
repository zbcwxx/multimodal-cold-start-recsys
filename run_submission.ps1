param(
  [string]$OutDir = "artifacts/real_eval_submission",
  [string]$Seeds = "42,43,44,45,46",
  [string]$RunTag = "submission",
  [string]$TextFeatureMode = "tfidf",
  [string]$Dataset = "ml100k"
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BenchmarkScript = Join-Path $ScriptDir "run_real_benchmark.py"

python -u $BenchmarkScript `
  --dataset $Dataset `
  --epochs 15 `
  --seeds $Seeds `
  --splits warm,user_cold,item_cold `
  --models popularity,mf,bpr,lightgcn,multimodal `
  --embedding-dims 32 `
  --text-feature-mode $TextFeatureMode `
  --max-train-samples 20000 `
  --max-train-steps 3200 `
  --max-eval-users 0 `
  --eval-candidate-size 0 `
  --warm-split-mode global_time `
  --warm-test-ratio 0.2 `
  --neg-sampling mixed `
  --weight-decay 1e-5 `
  --grad-clip 1.0 `
  --early-stop-patience 3 `
  --early-stop-min-delta 1e-4 `
  --early-stop-min-epochs 3 `
  --log-interval 50 `
  --run-tag $RunTag `
  --out-dir $OutDir
