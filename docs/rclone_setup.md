# rclone Setup Guide for `rag-kb`

This guide configures read-only Google Drive (`gdrive-ro`), Microsoft OneDrive (`onedrive`), and a unified `combine` remote (`rag-combined`) for `/home/ajit/rag-kb/sync_and_index.sh` while leaving the existing `gdrive` remote (`scope = drive.file`) completely untouched.

---

## Prerequisites & Safety

- rclone config file: `/home/ajit/.config/rclone/rclone.conf`
- Existing remote to preserve: `gdrive` (`type = drive`, `scope = drive.file`)
- Target local mirror: `/mnt/vm-storage/rag-docs` (`gdrive/` and `onedrive/` subfolders)

Back up your existing config before making changes:

```bash
cp -a /home/ajit/.config/rclone/rclone.conf /home/ajit/.config/rclone/rclone.conf.bak
```

> **Important:** Do **not** edit, rename, or re-authenticate `[gdrive]`. Create a separate `[gdrive-ro]` remote instead.

---

## Step 1: Create `gdrive-ro` (Google Drive, `drive.readonly` scope)

Run `rclone config`:

```bash
rclone config
```

At the prompts:

1. `e/n/d/r/c/s/q>` → enter `n` (New remote)
2. `name>` → enter `gdrive-ro`
3. `Storage>` → choose `drive` (Google Drive)
4. `client_id>` → press **Enter** (leave blank unless using your own OAuth client)
5. `client_secret>` → press **Enter**
6. `scope>` → choose `drive.readonly` (*Read-only access to file metadata and file contents*)
7. `service_account_file>` → press **Enter**
8. `Edit advanced config?` → `n`
9. `Use web browser to automatically authenticate rclone with remote?` → `y` (or `n` if headless/SSH, then run `rclone authorize "drive"` on a machine with a browser and paste the token)
10. `Configure this as a Shared Drive (Team Drive)?` → `n` (unless targeting a specific Shared Drive)
11. `Keep this "gdrive-ro" remote?` → `y`

---

## Step 2: Create `onedrive` (Microsoft OneDrive)

Still in `rclone config` (or run `rclone config` again):

1. `e/n/d/r/c/s/q>` → enter `n` (New remote)
2. `name>` → enter `onedrive`
3. `Storage>` → choose `onedrive` (Microsoft OneDrive)
4. `client_id>` → press **Enter**
5. `client_secret>` → press **Enter**
6. `region>` → choose `1` / `global` (Microsoft Cloud Global)
7. `Edit advanced config?` → `n`
8. `Use web browser to automatically authenticate rclone with remote?` → `y`
9. `Your choice` (config type) → choose `1` (`OneDrive Personal or Business`)
10. Select the drive index shown (`0`, etc.) and confirm `Is that okay?` → `y`
11. `Keep this "onedrive" remote?` → `y`

---

## Step 3: Create `rag-combined` (`combine` remote)

Once both `gdrive-ro:` and `onedrive:` exist, create the `combine` remote that maps them into `gdrive/` and `onedrive/` under `/mnt/vm-storage/rag-docs`:

### Option A: One-command creation (non-interactive)

```bash
rclone config create rag-combined combine upstreams "gdrive=gdrive-ro: onedrive=onedrive:"
```

### Option B: Interactive `rclone config`

1. `e/n/d/r/c/s/q>` → enter `n` (New remote)
2. `name>` → enter `rag-combined`
3. `Storage>` → choose `combine` (Combine several remotes into one)
4. `upstreams>` → enter:
   ```text
   gdrive=gdrive-ro: onedrive=onedrive:
   ```
5. `Edit advanced config?` → `n`
6. `Keep this "rag-combined" remote?` → `y`
7. `q` to quit `rclone config`.

Expected `[rag-combined]` section in `/home/ajit/.config/rclone/rclone.conf`:

```ini
[rag-combined]
type = combine
upstreams = gdrive=gdrive-ro: onedrive=onedrive:
```

---

## Step 4: Non-Destructive Verification

Confirm all remotes exist and `gdrive` is intact:

```bash
rclone listremotes
```

Expected output includes:

```text
gdrive:
gdrive-ro:
onedrive:
rag-combined:
```

List top-level directories without downloading anything:

```bash
rclone lsd gdrive-ro:
rclone lsd onedrive:
rclone lsd rag-combined:
```

`rclone lsd rag-combined:` should show two top-level directories: `gdrive` and `onedrive`.

Preview filtered files (including Google Docs/Sheets/Slides exported as `.docx`, `.xlsx`, `.pptx`):

```bash
rclone ls rag-combined: \
  --filter-from /home/ajit/rag-kb/rag-filters.txt \
  --ignore-case \
  --drive-export-formats docx,xlsx,pptx \
  --max-depth 2
```

Run a full end-to-end dry-run of the sync + indexer pipeline:

```bash
/home/ajit/rag-kb/sync_and_index.sh --dry-run
```

---

## Step 5: Enable Nightly Timer (After Verification)

Once `--dry-run` and an initial manual `/home/ajit/rag-kb/sync_and_index.sh` run look clean, enable the user systemd timer (runs nightly at 02:00 IST):

```bash
systemctl --user daemon-reload
systemctl --user enable --now rag-sync.timer
systemctl --user list-timers rag-sync.timer
```
