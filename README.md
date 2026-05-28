# lightgbm-ocaml

OCaml bindings to [LightGBM](https://github.com/microsoft/LightGBM) .

LightGBM is vendored as a git submodule and built from source via CMake. No system-wide installation required.

## Requirements

- OCaml >= 4.14.0
- dune >= 3.0
- CMake >= 3.16
- C++ compiler (clang++ or g++)

## Setup

```bash
# Clone with submodules
git clone --recursive https://github.com/vaaaaanquish/ocaml-lightgbm.git
cd ocaml-lightgbm/lightgbm-ocaml

# Build LightGBM from source
bash vendor/build_lgbm.sh

# Install OCaml dependencies
opam install ctypes ctypes-foreign

# Build
dune build
```

## Usage

### Training

```ocaml
let data = [|
  [| 1.0; 0.1; 0.2; 0.1 |];
  [| 0.7; 0.4; 0.5; 0.1 |];
  [| 0.9; 0.8; 0.5; 0.1 |];
  [| 0.2; 0.2; 0.8; 0.7 |];
  [| 0.1; 0.7; 1.0; 0.9 |];
|] in
let label = [| 0.0; 0.0; 0.0; 1.0; 1.0 |] in

let dataset = Lightgbm.Dataset.from_mat ~data ~label in
let booster = Lightgbm.Booster.train dataset ~params:[
  ("num_iterations", "100");
  ("objective", "binary");
  ("metric", "auc");
] in

Lightgbm.Booster.save_file booster "model.txt"
```

### Prediction

```ocaml
let booster = Lightgbm.Booster.from_file "model.txt" in
let result = Lightgbm.Booster.predict booster ~data:test_features in
(* result.(0) contains prediction values *)
```

### Feature analysis

```ocaml
let names = Lightgbm.Booster.feature_name booster in
let importance = Lightgbm.Booster.feature_importance booster in
List.iteri (fun i name ->
  Printf.printf "%s: %f\n" name importance.(i)
) names
```

