@echo off
REM Re-run every step after step 1 (keypoints are already in data\raw_keypoints).
REM Run from the project folder in the ai_ml_final conda environment.
python scripts\p0_make_split.py || exit /b 1
for %%E in ("raw E0_raw" "smooth_floor E1_smooth_floor" "toe_contact E2_toe_contact") do (
  for /f "tokens=1,2" %%a in (%%E) do (
    python scripts\p2_create_dataset_ballet.py --mode %%a --name %%b || exit /b 1
    for %%S in (42 43 44 45 46) do python scripts\p3_train_mlp_ballet.py --name %%b --seed %%S || exit /b 1
    python scripts\p4_predict_ballet.py --name %%b --seeds 42 43 44 45 46 || exit /b 1
  )
)
python scripts\p2_create_dataset_ballet.py --mode smooth_floor --velocity --name E3_smooth_floor_velocity || exit /b 1
python scripts\p2_create_dataset_ballet.py --mode smooth_floor --seq_length 60 --name E4_smooth_floor_win60 || exit /b 1
for %%N in (E3_smooth_floor_velocity E4_smooth_floor_win60) do (
  for %%S in (42 43 44 45 46) do python scripts\p3_train_mlp_ballet.py --name %%N --seed %%S || exit /b 1
  python scripts\p4_predict_ballet.py --name %%N --seeds 42 43 44 45 46 || exit /b 1
)
python scripts\p5_time_analysis.py || exit /b 1
python scripts\p6_summarize.py || exit /b 1
python scripts\p8_failure_analysis.py || exit /b 1
echo Done.
