open Ctypes

type t = {
  handle : unit ptr;
  _dataset : Dataset.t option;
}

let free t =
  ignore (Lightgbm_raw.lgbm_booster_free t.handle)

let params_to_string params =
  params
  |> List.map (fun (k, v) -> Printf.sprintf "%s=%s" k v)
  |> String.concat " "

let get_num_iterations params =
  match List.assoc_opt "num_iterations" params with
  | Some v -> int_of_string v
  | None -> 100

let train dataset ~params =
  let num_iterations = get_num_iterations params in
  let params_str = params_to_string params in
  let out = allocate (ptr void) null in
  Error.check (Lightgbm_raw.lgbm_booster_create
    (Dataset.handle dataset) params_str out);
  let handle = !@ out in
  let is_finished = allocate int 0 in
  for _ = 1 to num_iterations - 1 do
    Error.check (Lightgbm_raw.lgbm_booster_update_one_iter handle is_finished)
  done;
  let t = { handle; _dataset = Some dataset } in
  Gc.finalise free t;
  t

let from_file filename =
  let out_num_iterations = allocate int 0 in
  let out = allocate (ptr void) null in
  Error.check (Lightgbm_raw.lgbm_booster_create_from_modelfile
    filename out_num_iterations out);
  let t = { handle = !@ out; _dataset = None } in
  Gc.finalise free t;
  t

let predict t ~data =
  let nrow = Array.length data in
  let ncol = if nrow > 0 then Array.length data.(0) else 0 in
  let flat = CArray.make double (nrow * ncol) in
  Array.iteri (fun i row ->
    Array.iteri (fun j v ->
      CArray.set flat (i * ncol + j) v
    ) row
  ) data;
  let num_class_p = allocate int 0 in
  Error.check (Lightgbm_raw.lgbm_booster_get_num_classes t.handle num_class_p);
  let num_class = !@ num_class_p in
  let out_len = allocate int64_t Int64.zero in
  let out_result = CArray.make double (nrow * num_class) in
  Error.check (Lightgbm_raw.lgbm_booster_predict_for_mat
    t.handle
    (to_voidp (CArray.start flat))
    Lightgbm_raw.c_api_dtype_float64
    (Int32.of_int nrow) (Int32.of_int ncol)
    1
    Lightgbm_raw.c_api_predict_normal
    0 (-1) ""
    out_len (CArray.start out_result));
  if num_class > 1 then
    Array.init nrow (fun i ->
      Array.init num_class (fun j ->
        CArray.get out_result (i * num_class + j)))
  else
    [| Array.init nrow (fun i -> CArray.get out_result i) |]

let save_file t filename =
  Error.check (Lightgbm_raw.lgbm_booster_save_model
    t.handle 0 (-1) 0 filename)

let num_feature t =
  let out = allocate int 0 in
  Error.check (Lightgbm_raw.lgbm_booster_get_num_feature t.handle out);
  !@ out

let feature_name t =
  let nf = num_feature t in
  let buf_len = 256 in
  let buffers = Array.init nf (fun _ -> CArray.make char (buf_len + 1)) in
  let ptrs = CArray.make (ptr char) nf in
  Array.iteri (fun i buf -> CArray.set ptrs i (CArray.start buf)) buffers;
  let out_num = allocate int 0 in
  let out_buf_len = allocate size_t (Unsigned.Size_t.of_int 0) in
  Error.check (Lightgbm_raw.lgbm_booster_get_feature_names
    t.handle buf_len out_num
    (Unsigned.Size_t.of_int nf) out_buf_len
    (CArray.start ptrs));
  let actual_num = !@ out_num in
  List.init actual_num (fun i ->
    let p = CArray.get ptrs i in
    coerce (ptr char) string p)

let feature_importance t =
  let nf = num_feature t in
  let out = CArray.make double nf in
  Error.check (Lightgbm_raw.lgbm_booster_feature_importance
    t.handle 0 0 (CArray.start out));
  Array.init nf (fun i -> CArray.get out i)
