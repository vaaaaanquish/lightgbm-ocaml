let load_file path =
  let ic = open_in path in
  let features = ref [] in
  let labels = ref [] in
  (try while true do
    let line = input_line ic in
    let parts = String.split_on_char '\t' line in
    match parts with
    | label_s :: feat_strs ->
      labels := float_of_string label_s :: !labels;
      features := Array.of_list (List.map float_of_string feat_strs) :: !features
    | _ -> ()
  done with End_of_file -> ());
  close_in ic;
  (Array.of_list (List.rev !features), Array.of_list (List.rev !labels))

let () =
  let train_features, train_labels = load_file "data/regression.train" in
  let test_features, test_labels = load_file "data/regression.test" in

  let dataset = Lightgbm.Dataset.from_mat ~data:train_features ~label:train_labels in
  let params = [
    ("num_iterations", "100");
    ("objective", "regression");
    ("metric", "l2");
  ] in
  let booster = Lightgbm.Booster.train dataset ~params in

  let result = Lightgbm.Booster.predict booster ~data:test_features in
  let preds = result.(0) in

  let n = Array.length preds in
  let mse = ref 0.0 in
  Array.iteri (fun i label ->
    let pred = preds.(i) in
    let diff = label -. pred in
    mse := !mse +. diff *. diff;
    Printf.printf "%f, %f\n" label pred
  ) test_labels;
  let mse = !mse /. float_of_int n in
  Printf.printf "\nMSE: %f\n" mse;
  Printf.printf "RMSE: %f\n" (sqrt mse);
  Printf.printf "samples: %d\n" n;

  Lightgbm.Booster.save_file booster "regression_model.txt";
  Printf.printf "model saved to regression_model.txt\n"
