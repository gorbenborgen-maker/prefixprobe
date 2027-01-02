# Charmbracelet VHS script for prefixbrace demo GIF
Output demo.gif

Set Shell "bash"
Set FontSize 14
Set Width 1200
Set Height 700
Set Theme "Catppuccin Mocha"

Type "prefixbrace audit fixtures/bedrock_drift.jsonl"
Sleep 500ms
Enter
Sleep 4s

Type "prefixbrace audit fixtures/gemini_cache_drift.jsonl --format md"
Sleep 500ms
Enter
Sleep 3s
