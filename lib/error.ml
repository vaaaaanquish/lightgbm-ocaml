exception Lgbm_error of string

let () = Printexc.register_printer (function
  | Lgbm_error msg -> Some (Printf.sprintf "LightGBM error: %s" msg)
  | _ -> None)

let check ret =
  if ret = -1 then
    raise (Lgbm_error (Lightgbm_raw.lgbm_get_last_error ()))
  else if ret <> 0 then
    failwith (Printf.sprintf "unexpected LightGBM return value: %d" ret)
