open Ctypes
open Foreign

let vendor_lib_path =
  let dir = Filename.dirname Sys.executable_name in
  let candidates = [
    Filename.concat dir "../../vendor/install/lib";
    Filename.concat (Sys.getcwd ()) "vendor/install/lib";
  ] in
  List.find_opt Sys.file_exists
    (List.map (fun d -> Filename.concat d "lib_lightgbm.dylib") candidates)
  |> Option.map Filename.dirname

let () =
  match vendor_lib_path with
  | Some path ->
    let lib_path = Filename.concat path "lib_lightgbm.dylib" in
    ignore (Dl.dlopen ~filename:lib_path ~flags:[Dl.RTLD_NOW; Dl.RTLD_GLOBAL])
  | None ->
    ignore (Dl.dlopen ~filename:"lib_lightgbm.dylib" ~flags:[Dl.RTLD_NOW; Dl.RTLD_GLOBAL])

let c_api_dtype_float32 = 0
let c_api_dtype_float64 = 1
let c_api_predict_normal = 0

let lgbm_get_last_error =
  foreign "LGBM_GetLastError" (void @-> returning string)

let lgbm_dataset_create_from_mat =
  foreign "LGBM_DatasetCreateFromMat"
    (ptr void @-> int @-> int32_t @-> int32_t @-> int @->
     string @-> ptr void @-> ptr (ptr void) @-> returning int)

let lgbm_dataset_create_from_file =
  foreign "LGBM_DatasetCreateFromFile"
    (string @-> string @-> ptr void @-> ptr (ptr void) @-> returning int)

let lgbm_dataset_set_field =
  foreign "LGBM_DatasetSetField"
    (ptr void @-> string @-> ptr void @-> int @-> int @-> returning int)

let lgbm_dataset_free =
  foreign "LGBM_DatasetFree" (ptr void @-> returning int)

let lgbm_dataset_get_num_data =
  foreign "LGBM_DatasetGetNumData" (ptr void @-> ptr int @-> returning int)

let lgbm_dataset_get_num_feature =
  foreign "LGBM_DatasetGetNumFeature" (ptr void @-> ptr int @-> returning int)

let lgbm_booster_create =
  foreign "LGBM_BoosterCreate"
    (ptr void @-> string @-> ptr (ptr void) @-> returning int)

let lgbm_booster_create_from_modelfile =
  foreign "LGBM_BoosterCreateFromModelfile"
    (string @-> ptr int @-> ptr (ptr void) @-> returning int)

let lgbm_booster_free =
  foreign "LGBM_BoosterFree" (ptr void @-> returning int)

let lgbm_booster_update_one_iter =
  foreign "LGBM_BoosterUpdateOneIter"
    (ptr void @-> ptr int @-> returning int)

let lgbm_booster_predict_for_mat =
  foreign "LGBM_BoosterPredictForMat"
    (ptr void @-> ptr void @-> int @-> int32_t @-> int32_t @->
     int @-> int @-> int @-> int @-> string @->
     ptr int64_t @-> ptr double @-> returning int)

let lgbm_booster_get_num_classes =
  foreign "LGBM_BoosterGetNumClasses"
    (ptr void @-> ptr int @-> returning int)

let lgbm_booster_save_model =
  foreign "LGBM_BoosterSaveModel"
    (ptr void @-> int @-> int @-> int @-> string @-> returning int)

let lgbm_booster_get_num_feature =
  foreign "LGBM_BoosterGetNumFeature"
    (ptr void @-> ptr int @-> returning int)

let lgbm_booster_get_feature_names =
  foreign "LGBM_BoosterGetFeatureNames"
    (ptr void @-> int @-> ptr int @-> size_t @->
     ptr size_t @-> ptr (ptr char) @-> returning int)

let lgbm_booster_feature_importance =
  foreign "LGBM_BoosterFeatureImportance"
    (ptr void @-> int @-> int @-> ptr double @-> returning int)
