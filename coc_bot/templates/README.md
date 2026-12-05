# templates/

Reference images cropped from **your** BlueStacks screen. They are created by the
template helper, never by hand:

```
python run.py templates            # guided capture of everything that is missing
python run.py templates status     # what is captured / missing
python run.py templates verify     # score all templates on the current screen
```

* `<name>.png`: one template. Extra variants: `<name>__2.png`, `<name>__3.png`, ...
  (a match on any variant counts).
* `manifest.json`: capture resolution (templates are rescaled automatically if
  your resolution changes), optional per-template `threshold` and `search_region`.
* `digits/<font>/<char>_<n>.png`: glyphs for the digit reader, learned with
  `python run.py templates digits --font loot|home|builder|capacity|cost`.

The full list with instructions is in `templates_spec.py` (or `templates status`).
`gem_icon` is **required**: without it the bot refuses to upgrade or train.
