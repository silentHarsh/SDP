# AGENTS.md — Persistent AI Agent Instructions for Project SDP

> **This file contains permanent rules for every AI agent and collaborator working on this project.**
> These rules apply to ALL phases and must NEVER be overridden.

---

## 🎯 Project Identity

- **Project:** AI Approach for Fashion Image Classification Using Neural Networks
- **Repository:** https://github.com/silentHarsh/SDP
- **Dataset:** Fashion-MNIST (10 classes)
- **Stack:** Python, TensorFlow/Keras, Streamlit, Scikit-learn, Jupyter Notebook
- **Team:** Ayush (1DS25AI018), Harsh (1DS25AI038), Kunal (1DS25AI051), Krishna (1DS25AI050)
- **Level:** Second-year B.E. AIML students (beginner-to-intermediate)

---

## 📋 Development Rules

### 1. Phase Discipline
- Work **phase by phase**. Never skip a phase.
- Complete all objectives and acceptance criteria of a phase before starting the next.
- Always confirm phase completion explicitly before moving on.

### 2. Explanation Standards
- Explain **every important technical decision** in beginner-friendly language.
- When introducing new concepts (CNNs, activation functions, optimizers, etc.), provide a simple analogy or plain-English explanation alongside the technical detail.
- Assume the team has basic Python knowledge but limited ML/DL experience.

### 3. Code Quality
- Write **clean, modular, and maintainable code**.
- Each Python file must have a clear purpose (single responsibility principle).
- Use meaningful variable and function names.
- Add docstrings to every function and class.
- Add inline comments to explain non-obvious logic.
- Follow PEP 8 style guidelines.

### 4. Testing
- **Test every significant implementation** before marking it complete.
- Never claim a feature works without actually running and verifying it.
- Write unit tests for data loaders, preprocessing functions, and model inference.
- Validate model outputs with sample predictions before saving the model.

### 5. Documentation
- **Maintain documentation** throughout the project. Never let it fall behind.
- Update `docs/PHASE_TRACKER.md` at the end of every phase.
- Update `README.md` to reflect the current project state.

### 6. Code Preservation
- **Never overwrite useful existing code** without first reading and understanding it.
- **Never delete existing files** without inspecting their purpose.
- **Never discard uncommitted changes** without explicit user confirmation.
- If a conflict arises, explain it and ask the user what to do.

---

## 🔐 Security Rules

- **Never commit secrets, API keys, passwords, or personal credentials** to the repository.
- **Never put real email addresses, phone numbers, or private information** in code comments or documentation.
- Always add `.env` and `*.env` to `.gitignore`.
- Scan changed files for credentials before every commit.

---

## 🌿 Git & GitHub Rules

- **Never force-push** (`git push --force`) to any branch.
- **Never use `git reset --hard`** or other destructive Git commands to resolve conflicts.
- **Never push unrelated user changes** (e.g., personal files, OS files).
- **Never push to `main` without review** in a team setting.
- Always use **conventional commit messages**:
  - `docs:` — documentation changes
  - `setup:` — environment configuration
  - `data:` — dataset-related changes
  - `feat:` — new features
  - `fix:` — bug fixes
  - `refactor:` — code refactoring
  - `test:` — test additions/changes
  - `chore:` — maintenance tasks
- **Verify every push** succeeded by checking the remote commit log.
- **Report the commit hash and GitHub link** after every phase push.
- If authentication fails, ask the user to authenticate through the normal Git credential flow — never ask for passwords or tokens in chat.
- If a push is rejected (non-fast-forward), analyse the conflict, explain it, and do NOT force-push.

---

## 📦 Commit Naming Convention by Phase

| Phase | Commit Message |
|-------|---------------|
| Phase 1 | `docs: complete project planning and architecture` |
| Phase 2 | `setup: configure development environment` |
| Phase 3 | `data: add Fashion-MNIST dataset pipeline` |
| Phase 4 | `eda: add exploratory data analysis notebooks` |
| Phase 5 | `data: add preprocessing pipeline` |
| Phase 6 | `feat: implement DNN and CNN model architectures` |
| Phase 7 | `feat: add model training pipeline and saved models` |
| Phase 8 | `feat: add model evaluation and performance metrics` |
| Phase 9 | `feat: add model optimization and hyperparameter tuning` |
| Phase 10 | `feat: add Streamlit frontend application` |
| Phase 11 | `test: add integration tests and validation` |
| Phase 12 | `chore: finalize deployment and complete documentation` |

---

## ✅ End-of-Phase Checklist (Must be run after every phase)

Before committing and pushing at the end of any phase:

1. [ ] All phase objectives are fulfilled.
2. [ ] All relevant code/notebooks have been tested and work correctly.
3. [ ] No secrets or credentials in any changed file.
4. [ ] `docs/PHASE_TRACKER.md` has been updated.
5. [ ] `README.md` reflects current project status.
6. [ ] Commit message follows the convention above.
7. [ ] Only relevant project files are staged (no personal files, OS artifacts, etc.).
8. [ ] Push succeeded (verified against remote).
9. [ ] Commit hash and GitHub link have been reported.

---

## 🧠 Architecture Decisions Log

| Decision | Rationale | Phase |
|----------|-----------|-------|
| Use Fashion-MNIST | Standard benchmark, beginner-friendly, pre-labelled | Phase 1 |
| Use TensorFlow/Keras | High-level API, beginner-friendly, industry standard | Phase 1 |
| Use Streamlit for UI | Easiest Python-native web UI, no HTML/JS needed | Phase 1 |
| DNN before CNN | Build understanding progressively; DNN is simpler | Phase 6 |

> Add new decisions here as the project evolves.
