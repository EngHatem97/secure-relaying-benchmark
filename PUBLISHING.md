# Publishing this repository and archiving it on Zenodo

Target location: https://github.com/EngHatem97/secure-relaying-benchmark
(the repository has been created, private and empty).

1. Upload the files. Either open the repository on GitHub, choose *Add file > Upload files*,
   and drag in everything from this folder (including the `figures` and `results` folders), or
   run from this folder:
   ```bash
   git init -b main && git add . && git commit -m "Secrecy benchmark v1.0.0"
   git remote add origin https://github.com/EngHatem97/secure-relaying-benchmark.git
   git push -u origin main
   ```
2. Make the repository public (Settings > General > Danger Zone > Change visibility).
3. Sign in to https://zenodo.org with GitHub, open *Account > GitHub*, click *Sync now*, and
   switch `EngHatem97/secure-relaying-benchmark` on.
4. On GitHub, create a release with the tag `v1.0.0`. Zenodo archives it automatically and assigns
   a DOI, using the metadata in `.zenodo.json`.
5. Replace `zenodo.XXXXXXX` in `README.md` and `CITATION.cff`, and the highlighted `[record]`
   fields in the manuscript (abstract, Section 1.3, Data availability), with the new DOI. Use the
   *concept* DOI if the link should always resolve to the latest version.
