# Aurigin presentation skill for Codex

This is a project-specific Agent Skill, not the final presentation. Install the entire `aurigin-presentation` folder inside the repository's `..` directory (Codex project-scoped skill convention). Keep its references and scripts with SKILL.md.

From the Aurigin_project root, if the downloaded ZIP is in your Downloads directory:

```bash
mkdir -p .agents/skills
unzip ~/Downloads/aurigin-presentation.zip -d .agents/skills
```

Restart or reopen Codex if necessary, then invoke:

> $aurigin-presentation Build the complete internship presentation from the current repository. Follow the skill, verify all evidence, generate real figures, and deliver the animated editable PPTX, standalone PDF, source and QA reports. Do not retrain models or change experiment artifacts.

If the skill is not listed in your Codex version, explicitly ask Codex to read `.agents/skills/aurigin-presentation/SKILL.md` and follow it with its references.

The supplied assignment and prior review are bundled for context. The review contains historical local paths and findings that must be verified against current project data; don't publish the bundled private review/assignment unless appropriate. No final deck or repository results have been generated or verified by this skill package itself. The checker is a structural helper, not a PowerPoint playback or text-overflow test.
