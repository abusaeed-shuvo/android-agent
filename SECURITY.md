# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities **privately** via GitHub's private
vulnerability reporting:

1. Go to the repository on GitHub.
2. Open the **Security** tab.
3. Select **Report a vulnerability** and describe the issue.

Alternatively, contact the maintainer through the repository's GitHub profile.
Please do not open a public issue for a security problem, and do not include
working exploit details in public.

## Scope notes for this project

`android-agent` runs local ADB commands against a device you control. In
particular:

- `--execute` mode sends real input (tap/swipe/text/key) commands to the
  connected phone. Dry-run is the default for this reason.
- Screenshots and logs can contain personal information from your screen.
  They are git-ignored by default; review them before sharing (e.g. in a
  bug report) and consider redacting notifications, messages, and account info.
- Never commit `.env` files, API keys, or device-specific identifiers.

## Response expectations

This is a small, work-in-progress project maintained in spare time. Reports
will be acknowledged as time permits; there is currently no guaranteed
response timeline or released versions to patch.
