(lang dune 3.0)

(name lightgbm)

(generate_opam_files true)

(package
 (name lightgbm)
 (synopsis "OCaml bindings to the LightGBM gradient boosting library")
 (depends
  (ocaml (>= 4.14.0))
  (dune (>= 3.0))
  (ctypes (>= 0.20.0))
  (ctypes-foreign (>= 0.18.0))))
