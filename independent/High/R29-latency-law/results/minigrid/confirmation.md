# MiniGrid confirmation runs: tests of PREDICTIONS.md

## conf10: 10×10, D = 15, 90 runs, 9/9 cells in the fits

- M1 PASS: path front = 1.104·law + 14,581, R² 0.927 (needs slope in [0.90, 1.45], R² ≥ 0.85)
- M2 frozen three-term fit PASS: median |error| 6.8%, identity R² 0.982 (needs ≤ 15%, ≥ 0.85)
- M2 against the frozen plain fit PASS: plain fit median |error| 18.0%, identity R² 0.924 (three-term must be smaller)
- M3 PASS: refit 0.887·law + 3.68·K + 10,556, R² 0.987 (needs coefficient on K in [1.5, 5.0])
  reported, 95% bootstrap intervals (runs resampled within cells): plain slope [0.997, 1.413], intercept [13,419, 16,160]; three-term law coefficient [0.764, 1.201], K coefficient [2.69, 4.62], constant [9,454, 12,575]
- M4 PASS: 54/54 runs with the first reward during warm-up reached the start (needs ≥ 95%); 35/36 of the others
- M5 PASS: greedy success = 1.113·law + 14,808, R² 0.834 (needs R² below the path front's 0.927)
  greedy success before the path front in 49/80 runs where both arrived

## conf12: 12×12, D = 19, 90 runs, 5/9 cells in the fits

- M1 PASS: path front = 1.360·law + 20,797, R² 0.992 (needs slope in [0.90, 1.45], R² ≥ 0.85)
- M2 frozen three-term fit PASS: median |error| 5.9%, identity R² 0.981 (needs ≤ 15%, ≥ 0.85)
- M2 against the frozen plain fit PASS: plain fit median |error| 10.7%, identity R² 0.985 (three-term must be smaller)
- M3 PASS: refit 1.222·law + 2.75·K + 19,887, R² 0.993 (needs coefficient on K in [1.5, 5.0])
  reported, 95% bootstrap intervals (runs resampled within cells): plain slope [1.075, 1.692], intercept [16,800, 32,465]; three-term law coefficient [0.179, 1.958], K coefficient [-14.40, 21.95], constant [13,060, 35,422]
- M4 FAIL: 25/27 runs with the first reward during warm-up reached the start (needs ≥ 95%); 32/63 of the others
- M5 PASS: greedy success = 0.939·law + 23,188, R² 0.972 (needs R² below the path front's 0.992)
  greedy success before the path front in 33/48 runs where both arrived

## Across the two rooms

- M3 FAIL: coefficient on K 3.68 at 10×10 and 2.75 at 12×12 (needs 12×12 ≥ 10×10)
- M4 FAIL: 12×12 runs with the first reward after warm-up that reached the start: 32/63 (needs fewer than half)
- M5 PASS: greedy success preceded the path front in 82/128 runs (64%; needs 40–80%)

## long16: 16×16, D = 27, 45 runs

- M6 PASS: path front reached the start in 11/45 runs; a majority of seeds arrived in 0/9 cells (needs fewer than half of the runs and no such cell)
  K=250 n=1 law=6500: arrived 1/5, final path fronts 27,0,0,0,0 of 27, updates 313000,313000,313000,313000,313000
  K=250 n=3 law=2000: arrived 0/5, final path fronts 0,0,0,20,0 of 27, updates 304000,304000,304000,304000,304000
  K=250 n=10 law=500: arrived 1/5, final path fronts 27,0,9,0,0 of 27, updates 47750,301000,301000,301000,301000
  K=1000 n=1 law=26000: arrived 1/5, final path fronts 0,0,0,27,0 of 27, updates 352000,352000,352000,182750,352000
  K=1000 n=3 law=8000: arrived 2/5, final path fronts 27,0,0,27,0 of 27, updates 62750,316000,316000,98250,316000
  K=1000 n=10 law=2000: arrived 2/5, final path fronts 27,0,27,0,0 of 27, updates 69250,304000,48500,304000,304000
  K=4000 n=1 law=104000: arrived 1/5, final path fronts 0,0,0,27,0 of 27, updates 508000,508000,508000,440250,508000
  K=4000 n=3 law=32000: arrived 2/5, final path fronts 27,0,0,12,0 of 27, updates 96750,364000,364000,364000,364000
  K=4000 n=10 law=8000: arrived 1/5, final path fronts 12,0,27,0,0 of 27, updates 316000,316000,69750,316000,316000

## cross9n1: SimpleCrossing 9×9, D = 14, 45 runs, 9/9 cells in the fits

- path front reached the start in 40/45 runs; first reward after warm-up in 18/45 runs, of which 13 reached the start
- X1 PASS: path front = 1.422·law + 16,857, R² 0.888 (needs slope in [0.90, 1.45], R² ≥ 0.85)
- X2 FAIL: refit 1.059·law + 5.57·K + 10,906, R² 0.979 (needs law coefficient in [0.8, 1.2] and K coefficient in [1.5, 5.0])
  reported, 95% bootstrap intervals (runs resampled within cells): plain slope [1.058, 1.846], intercept [14,519, 24,153]; three-term law coefficient [0.591, 1.567], K coefficient [2.34, 8.87]
- X3 PASS: greedy success = 1.141·law + 17,623, R² 0.421 (needs R² below the path front's 0.888)
  greedy success before the path front in 21/29 runs where both arrived; greedy success arrived in 31/45 runs

## cross9n2: SimpleCrossing 9×9, D = 14, 45 runs, 9/9 cells in the fits

- path front reached the start in 39/45 runs; first reward after warm-up in 18/45 runs, of which 13 reached the start
- X1 FAIL: path front = 1.227·law + 21,493, R² 0.769 (needs slope in [0.90, 1.45], R² ≥ 0.85)
- X2 FAIL: refit 0.726·law + 7.71·K + 13,266, R² 0.970 (needs law coefficient in [0.8, 1.2] and K coefficient in [1.5, 5.0])
  reported, 95% bootstrap intervals (runs resampled within cells): plain slope [1.030, 2.413], intercept [15,963, 24,720]; three-term law coefficient [0.429, 2.032], K coefficient [4.62, 10.43]
- X3 FAIL: greedy success = 2.093·law + 16,035, R² 0.841 (needs R² below the path front's 0.769)
  greedy success before the path front in 24/29 runs where both arrived; greedy success arrived in 31/45 runs

## cross11n5: SimpleCrossing 11×11, D = 21, 45 runs, 0/9 cells in the fits

- path front reached the start in 2/45 runs; first reward after warm-up in 36/45 runs, of which 0 reached the start
- X4 PASS: expected fewer than half of the runs to reach the start

