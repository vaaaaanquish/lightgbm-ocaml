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
  let train_features, train_labels = load_file "data/binary.train" in
  let test_features, test_labels = load_file "data/binary.test" in

  let dataset = Lightgbm.Dataset.from_mat ~data:train_features ~label:train_labels in
  let params = [
    ("num_iterations", "100");
    ("objective", "binary");
    ("metric", "auc");
  ] in
  let booster = Lightgbm.Booster.train dataset ~params in

  let result = Lightgbm.Booster.predict booster ~data:test_features in
  let preds = result.(0) in

  let tp = ref 0 in
  Array.iteri (fun i label ->
    let pred = preds.(i) in
    if (label = 1.0 && pred > 0.5) || (label = 0.0 && pred <= 0.5) then
      incr tp;
    Printf.printf "%f, %f\n" label pred
  ) test_labels;

  Printf.printf "\nfeature importance:\n";
  let names = Lightgbm.Booster.feature_name booster in
  let importance = Lightgbm.Booster.feature_importance booster in
  List.iteri (fun i name ->
    Printf.printf "  %s: %f\n" name importance.(i)
  ) names;

  Printf.printf "\nresult: %d / %d\n" !tp (Array.length preds);

  Lightgbm.Booster.save_file booster "binary_model.txt";
  Printf.printf "model saved to binary_model.txt\n";

  let loaded = Lightgbm.Booster.from_file "binary_model.txt" in
  let result2 = Lightgbm.Booster.predict loaded ~data:test_features in
  let preds2 = result2.(0) in
  Printf.printf "loaded model prediction count: %d\n" (Array.length preds2)
