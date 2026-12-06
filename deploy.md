# Deploy RAG_AGENT_SIMPLE

Two parts:

1. **Push the project to GitHub** (steps 0 to 4)
2. **Deploy it to Render from GitHub** (steps 5 to 9): Render builds the web app (`app.py`) and gives you a public URL

Run every command in the terminal **from inside the project folder**.

```bash
cd ~/rag_agent_simple
```

---

# Part 1: Push to GitHub

## 0. One-time setup (skip any step that's already done)

### 0.1 Check that git and the GitHub CLI are installed

```bash
git --version
gh --version
```

If either is missing, install it with Homebrew:

```bash
brew install git gh
```

### 0.2 Tell git who you are

Git puts this name and email on every commit. Use the email tied to your GitHub account.

```bash
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
git config --global init.defaultBranch main
```

Check it:

```bash
git config --global --list
```

### 0.3 Connect your GitHub account

```bash
gh auth login
```

Answer the prompts like this:

| Prompt | Answer |
|---|---|
| Where do you use GitHub? | `GitHub.com` |
| Preferred protocol for Git operations? | `HTTPS` |
| Authenticate Git with your GitHub credentials? | `Yes` |
| How would you like to authenticate? | `Login with a web browser` |

It prints a one-time code and opens your browser. Paste the code, click **Authorize**, and
you're connected. Confirm with:

```bash
gh auth status
```

You should see `✓ Logged in to github.com account <your-username>`.

> Already ran `gh auth status` and it says you're logged in? Skip this step.

---

## 1. Make sure secrets and generated files stay out of the repo

The project's `.gitignore` already excludes these:

| Ignored | Why |
|---|---|
| `.env` | holds your **OpenAI API key**. It must never go to GitHub |
| `.venv/` | your local Python environment (large, machine-specific) |
| `__pycache__/`, `.pytest_cache/` | Python cache files |
| `index/` | the FAISS index; rebuild it with `python ingest.py` |
| `.fastembed_cache/` | downloaded embedding model (large) |
| `chat_history.json`, `chat_history.tmp` | your personal chat history |

Also ignore macOS's `.DS_Store` files:

```bash
echo ".DS_Store" >> .gitignore
```

`.env.example` (the template with no real key) **is** committed so others know what to fill in.

---

## 2. Turn the folder into a git repository and make the first commit

```bash
git init
git add .
```

**Before committing, check that `.env` is not staged:**

```bash
git status
git check-ignore -v .env
```

- `git status` should list files like `main.py`, `rag.py`, `app.py`, `render.yaml`, `.python-version`, `.streamlit/`, `docs/…`, but **not** `.env`, `index/`, or `.fastembed_cache/`.
- `git check-ignore -v .env` should print `.gitignore:1:.env	.env`, which confirms it's ignored.

If `.env` shows up in `git status`, stop and run `git rm --cached .env`, then check again.

Now commit:

```bash
git commit -m "Initial commit: simple RAG agent"
```

---

## 3. Create the GitHub repo and push, all in one command

```bash
gh repo create rag_agent_simple --private --source=. --remote=origin --push
```

What each flag does:

| Flag | Meaning |
|---|---|
| `rag_agent_simple` | the repo's name on GitHub (change it if you like) |
| `--private` | only you can see it. Use `--public` to make it visible to everyone |
| `--source=.` | use the current folder as the repo's contents |
| `--remote=origin` | adds the GitHub repo as the remote named `origin` |
| `--push` | pushes your commit right away |

Open it in the browser:

```bash
gh repo view --web
```

**Done.** Your project is on GitHub at `https://github.com/<your-username>/rag_agent_simple`.

---

## 4. Pushing future changes

Each time you change something:

```bash
git status                       # see what changed
git add .                        # stage everything (.gitignore still applies)
git commit -m "Describe what you changed"
git push
```

---

## Alternative: without the GitHub CLI (website + plain git)

If you'd rather not use `gh`:

1. Go to <https://github.com/new>.
2. Repository name: `rag_agent_simple`. Pick Private or Public.
   **Don't** tick "Add a README", ".gitignore", or "license" because the project already has them.
3. Click **Create repository**.
4. Back in the terminal (after doing steps 1 and 2 above):

```bash
git remote add origin https://github.com/<your-username>/rag_agent_simple.git
git branch -M main
git push -u origin main
```

When git asks for a password, paste a **Personal Access Token**, not your GitHub password.
Create one at <https://github.com/settings/tokens> (classic token, `repo` scope).
Running `gh auth login` once avoids this step entirely.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `remote origin already exists` | `git remote set-url origin https://github.com/<your-username>/rag_agent_simple.git` |
| `Repository not found` on push | Check the username/repo name in `git remote -v`, and that `gh auth status` shows the right account |
| `rejected … fetch first` | The GitHub repo has files yours doesn't (e.g. you ticked "Add a README"). Run `git pull origin main --rebase`, then `git push` |
| `Authentication failed` | Run `gh auth login` again, then `gh auth setup-git` |
| `ModuleNotFoundError: No module named 'langchain_community'` (or another package) when running the app locally | The app was started from a Python without the project's packages. Run `source .venv/bin/activate`, `pip install -r requirements.txt`, then `python -m streamlit run app.py` (see step 5) |
| You accidentally pushed `.env` | **Revoke the key right away** at <https://platform.openai.com/api-keys> and create a new one. Then `git rm --cached .env`, commit, and push. The old key stays in git history, so revoking it is the only real fix |

---

# Part 2: Deploy to Render

## What the deployment files do

| File | What it does |
|---|---|
| `app.py` | The web page (Streamlit). Same pipeline as `main.py`: safety check, retrieve, OpenAI answer, self-critique, safety check |
| `render.yaml` | A Render "Blueprint": the build command, start command, health check and the settings the app reads from the environment |
| `.python-version` | Pins Python `3.12.8`, the version the project is tested on |
| `.streamlit/config.toml` | Runs Streamlit in server mode and turns off its usage statistics |
| `requirements.txt` | Now also installs `streamlit` |

What happens on Render:

```
git push  ──►  Render pulls the repo
               build:  pip install -r requirements.txt && python ingest.py
                       (installs packages, downloads the embedding model, builds index/)
               start:  streamlit run app.py --server.port $PORT --server.address 0.0.0.0
               ──►  https://rag-agent-simple.onrender.com
```

`index/` is in `.gitignore`, so it isn't on GitHub. The build step rebuilds it from `docs/` on every deploy.

**Chat memory is per visitor.** `main.py` saves one `chat_history.json`, which would be shared by every visitor on a website and wiped on every restart.
`app.py` instead keeps each visitor's conversation in their own browser session. It is gone when they close or refresh the tab.

---

## 5. Test the web app on your computer first

```bash
python -m venv .venv               # only the first time (creates the virtual environment)
source .venv/bin/activate          # every new terminal: your prompt then starts with (.venv)
pip install -r requirements.txt    # includes streamlit
python -m streamlit run app.py
```

> **Why `python -m streamlit` and not just `streamlit`?** If Anaconda (or another Python) is installed,
> a plain `streamlit` can start *that* Python's Streamlit, which doesn't have this project's packages.
> You then get `ModuleNotFoundError: No module named 'langchain_community'` (or `fastembed`, `openai`…).
> `python -m streamlit` always uses the same Python as `python`, which is the `.venv` one once activated.
> Check with `which python`: it should end in `rag_agent_simple/.venv/bin/python`.

Open <http://localhost:8501>, ask *"What was the efficacy rate of T001?"*, and check you get *78%* with a source.
Press `Ctrl+C` in the terminal to stop it.

If you changed anything, push it (step 4):

```bash
git add .
git commit -m "Add Streamlit web app and Render config"
git push
```

---

## 6. Create the service on Render

1. Sign up or log in at <https://dashboard.render.com>. **Sign in with GitHub** is easiest.
2. Click **New +** → **Blueprint**.
3. **Connect GitHub** if asked, and give Render access to the `rag_agent_simple` repo
   ("Only select repositories" → pick it → **Install**).
4. Pick the `rag_agent_simple` repo. Render finds `render.yaml` and shows one web service, **rag-agent-simple**.
5. Render asks for the values marked `sync: false`:

   | Variable | What to enter |
   |---|---|
   | `OPENAI_API_KEY` | your key from <https://platform.openai.com/api-keys> (the same one in your local `.env`) |
   | `APP_PASSWORD` | **optional.** A password visitors must type before chatting. Leave it empty for a fully public site |
   | `HF_TOKEN` | **optional, recommended.** A free Hugging Face token, used to download the embedding model at build time. See below |

6. Click **Apply** (or **Deploy Blueprint**).

**Getting a Hugging Face token (free, 2 minutes):**

1. Sign up or log in at <https://huggingface.co>.
2. Go to <https://huggingface.co/settings/tokens> → **Create new token**.
3. Token type: **Read**. Name: anything, e.g. `render-rag-agent`. Click **Create token**.
4. Copy the token (it starts with `hf_`) and paste it as `HF_TOKEN` in Render.

Without it, the build still works, but Hugging Face rate-limits anonymous downloads more strictly,
and Render's servers share IP addresses with many other apps, so a build can occasionally fail
with a `429 Too Many Requests` error. The token avoids that.

> **Should you set `APP_PASSWORD`?** Every question makes two OpenAI calls, billed to **your** account.
> With a public URL and no password, anyone who finds the link can spend your OpenAI credit.
> Set a password if you only want to share the app with specific people.

---

## 7. Watch the first deploy

Open the service → **Logs**. The first build takes a few minutes. You should see:

```
[ingest] 4 document page(s) -> 49 chunks
[ingest] Loading the embedding model (downloads ~65 MB the very first time)...
[ingest] Saved the index to /opt/render/project/src/index/
...
==> Your service is live 🎉
```

Your app is at the URL at the top of the service page, e.g. `https://rag-agent-simple.onrender.com`.
(If that name is taken, Render adds a few letters at the end.)

---

## 8. Updating the live site

`render.yaml` sets `autoDeploy: true`, so every push to `main` redeploys automatically:

```bash
git add .
git commit -m "Describe what you changed"
git push            # Render rebuilds and redeploys in a few minutes
```

**Adding documents:** put new `.pdf` / `.txt` / `.md` files in `docs/`, commit, and push. The build rebuilds the index from them.

**Changing the key or password:** Render dashboard → your service → **Environment** → edit → **Save, rebuild, and deploy**.
You don't need to push anything to change these.

---

## 9. Free plan: what to expect

| Behavior | Why / what to do |
|---|---|
| The first visit after a quiet spell takes ~1 minute | Free services **sleep after 15 minutes** without traffic and wake on the next visit. Upgrade the plan to stop this |
| Spinner "Loading the documents and the embedding model..." on the first question after waking | The model loads into memory once per start, then every visitor shares it |
| `Out of memory` / restarts in the logs | The free plan has 512 MB of RAM. The app peaked at about 370 MB in testing, so there is room but not much. Adding many large documents adds to it. The **Starter** plan doubles the memory |
| Sidebar says *Offline mode (no OPENAI_API_KEY set)* | The key is missing or misspelled in **Environment**. Fix it there and redeploy |
| Answers say the AI failed, then show passages | Usually the OpenAI account is out of credit or the key is wrong. Turn on **Show debug notes** in the sidebar to see the error |
| Build fails at `pip install` | Read the first red error in **Logs**. Usually a package version problem. Check that `requirements.txt` works locally in a fresh `.venv` |
| Build log says `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN…` | Only a warning: the build carries on. `render.yaml` now hides it (`HF_HUB_VERBOSITY=error`), so you see it only if the service was created before that change: push the latest `render.yaml`, then add `HF_TOKEN` (see step 6) under **Environment** → **Save, rebuild, and deploy**. Render only asks for `sync: false` values when a Blueprint is first created, so for an existing service you add it by hand |
| Build fails with `bash: line 1: Collecting: command not found` (the log shows ``Running build command '`pip install …`'``) | The Build Command was saved with backticks around it. Service → **Settings** → **Build Command** → remove the backticks, check the Start Command too → **Save** → **Manual Deploy** → **Deploy latest commit** |
| Build fails with `429 Too Many Requests` from `huggingface.co` | Hugging Face rate-limited the anonymous download. Add `HF_TOKEN` (see step 6) and redeploy |

### Deploying without `render.yaml` (dashboard only)

If you'd rather click through the dashboard, choose **New +** → **Web Service**, pick the repo, and fill in the fields below.

> **Copy only the text inside the grey boxes. No backticks (`` ` ``), no quotes.**
> Render runs these fields in bash, where backticks mean "run this, then run its *output* as a command".
> A Build Command wrapped in backticks installs everything and then fails with
> `bash: line 1: Collecting: command not found`.

**Language:** `Python 3` · **Instance Type:** `Free`

**Build Command**

```
pip install -r requirements.txt && python ingest.py
```

**Start Command**

```
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

**Health Check Path** (under **Advanced**)

```
/_stcore/health
```

**Environment Variables** (under **Environment**). Type the values exactly as shown, with no backticks or quotes:

| Key | Value |
|---|---|
| OPENAI_API_KEY | your OpenAI key (starts with sk-) |
| OPENAI_MODEL | gpt-4.1-mini |
| HF_HUB_VERBOSITY | error |
| HF_TOKEN | optional: your Hugging Face token (starts with hf_, see step 6) |
| APP_PASSWORD | optional: a password for visitors |

The Python version comes from the repo's `.python-version` file, so you don't need to set it here.

---

## After cloning on another machine

Anyone (including you on a new computer) can get it running with:

```bash
git clone https://github.com/<your-username>/rag_agent_simple.git
cd rag_agent_simple
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your OpenAI API key into .env
python ingest.py            # rebuild the index/ folder
python main.py              # chat in the terminal
python -m streamlit run app.py   # or chat in the browser at http://localhost:8501
```
