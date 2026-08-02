# Newsflow local demo

Double-click **`Start Newsflow.bat`** in the repository root, or run it from a terminal.
From PowerShell the equivalent is:

```powershell
.\scripts\newsflow.ps1
```

The launcher loads the existing content recommender and prepared MIND catalog, then
opens `http://127.0.0.1:8080`. The first load takes several seconds on CPU. Choose among
five sample reading profiles, inspect the recommendation explanations, or search all
65,238 articles. Press `Ctrl+C` in the terminal to stop the server.

Use another port if 8080 is occupied. Both launchers pass arguments straight through:

```powershell
.\scripts\newsflow.ps1 --port 8765
.\"Start Newsflow.bat" --port 8765
```
