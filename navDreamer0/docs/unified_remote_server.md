# Unified Server-Side NavDreamer Deployment

This mode keeps only AirSim capture and ego-planner execution on the local machine.
The server receives the first RGB frame and the user instruction, then runs:

1. wan2.2 image-to-video generation
2. video quality/VLM filtering
3. Pi3 camera-pose decoding
4. MoGe2 metric scale estimation
5. waypoint response back to the local AirSim client

## Local AirSim Client

Set `src/airsim/config.json`:

```json
{
  "navdreamer": {
    "remote_server": {
      "enabled": true,
      "endpoint": "http://YOUR_SERVER_IP:8020/plan",
      "api_key": "",
      "timeout_sec": 900.0,
      "disable_fallback": true,
      "execution_mode": "ego_planner"
    },
    "precomputed_raw_json": {
      "enabled": false
    }
  }
}
```

You can also leave `endpoint` empty and set:

```bash
set NAVDREAMER_SERVER_URL=http://YOUR_SERVER_IP:8020/plan
```

The local client sends only:

```json
{
  "instruction": "fly to the target",
  "image_b64": "first AirSim RGB frame",
  "target_waypoints": 6
}
```

It receives `waypoints_norm` and `scale`, converts them to AirSim world coordinates from the current drone pose, then executes with ego-planner.

## Server

Install the server-side dependencies for NavDreamer, Pi3, and MoGe2. Then run from `navDreamer0/src/airsim`:

```bash
python navdreamer_remote_server.py --config config.json --host 0.0.0.0 --port 8020
```

The server reads the same `navdreamer` config section. To run Pi3 and MoGe2 in the same server process, keep:

```json
{
  "navdreamer": {
    "server": {
      "local_pi3": {
        "enabled": true,
        "repo_path": "../../../pi3/Pi3-main"
      },
      "local_moge2": {
        "enabled": true,
        "repo_path": "../../../moge2/MoGe-main"
      }
    }
  }
}
```

If you prefer separate Pi3/MoGe2 processes on the same server machine, set those `enabled` values to `false` and point `navdreamer.pi3.endpoint` and `navdreamer.moge2.endpoint` at `127.0.0.1` services.

## Health Check

```bash
curl http://YOUR_SERVER_IP:8020/healthz
```

Expected fields include `video_sampler_enabled`, `local_pi3`, and `local_moge2`.
