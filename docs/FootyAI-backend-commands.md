# FootyAI backend commands

## Start or restart the backend

Open PowerShell on the computer running SQL Server. To restart FootyAI, press Ctrl+C in the PowerShell window that is already running the backend, then run these commands.

```powershell
cd D:\Projects\football_summary
$env:FOOTY_SQL_SERVER = 'Sinisters\SQLEXPRESS'
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Leave PowerShell open. The backend is ready when it reports `Application startup complete.`

## Connect the app

Connect your phone to the same Wi-Fi as the computer and enter this address in FootyAI’s **Server Settings**.

```text
http://192.168.18.11:8000
```

## Apply feature flag changes

Edit `features.yaml` to turn existing features on or off. Reopen the Upload screen to refresh the multi-video button, or reopen the results screen and generate a fresh written summary. Restart the backend after Python code changes. YAML flag changes take effect without a backend restart.
