open Ctypes

type t = {
  handle : unit ptr;
}

let handle t = t.handle

let free t =
  ignore (Lightgbm_raw.lgbm_dataset_free t.handle)

let from_mat ~data ~label =
  let nrow = Array.length data in
  let ncol = if nrow > 0 then Array.length data.(0) else 0 in
  let flat = CArray.make double (nrow * ncol) in
  Array.iteri (fun i row ->
    Array.iteri (fun j v ->
      CArray.set flat (i * ncol + j) v
    ) row
  ) data;
  let out = allocate (ptr void) null in
  Error.check (Lightgbm_raw.lgbm_dataset_create_from_mat
    (to_voidp (CArray.start flat))
    Lightgbm_raw.c_api_dtype_float64
    (Int32.of_int nrow) (Int32.of_int ncol)
    1 "" null out);
  let handle = !@ out in
  let label_len = Array.length label in
  let c_label = CArray.make float label_len in
  Array.iteri (fun i v -> CArray.set c_label i v) label;
  Error.check (Lightgbm_raw.lgbm_dataset_set_field
    handle "label"
    (to_voidp (CArray.start c_label))
    label_len
    Lightgbm_raw.c_api_dtype_float32);
  let t = { handle } in
  Gc.finalise free t;
  t

let from_file path =
  let out = allocate (ptr void) null in
  Error.check (Lightgbm_raw.lgbm_dataset_create_from_file
    path "" null out);
  let t = { handle = !@ out } in
  Gc.finalise free t;
  t
