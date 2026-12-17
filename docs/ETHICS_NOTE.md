# Ethics, Privacy and Impact Note: PPE Compliance Monitor

*AIC-304 Computer Vision, Bahria University. Muhammad Dayyan Munir and Ayesha Javed.*

**Purpose and limits.** The system helps a site safety officer notice workers without a
helmet or safety vest inside a danger zone. It is a safety aid, not a disciplinary tool.
An alert is a prompt for a person to check, never an automatic penalty. Alerts are about
missing equipment at a place and time, not about who the worker is: the system does not
recognise faces or identities, and track IDs are temporary numbers that reset for each
video or session.

**What is stored and for how long.**

| Data | Stored? | Who can see it | Retention |
|---|---|---|---|
| Live camera video | No. Frames are processed in memory and discarded | safety officer, live on the local dashboard only | – |
| Annotated video | Not in deployment (made once for the course demo, faces blurred) | – | – |
| Alert record (time, camera, zone, track ID, violation type) | Yes, `results/dashboard/<session>/alerts.csv` on the site laptop | safety officer; site manager on request, as counts only | 30 days, then deleted |
| Alert snapshot | Yes, **faces pixelated** before saving, same folder | safety officer only | 30 days, then deleted |
| False-alarm marks by the officer | Yes, in the alert record | safety officer | 30 days |

The laptop account is password-protected and the dashboard listens only on `localhost`,
so nobody else on the network can open it.

Nothing is sent to a cloud service; the dashboard runs only on `localhost`. Deletion after
30 days is a one-line scheduled command (setup guide, section 6). The officer may delete
an alert and its snapshot earlier if it was a false alarm.

**Privacy protection.** Faces are pixelated on screen and in every stored snapshot. Two
layers: (1) the OpenCV YuNet face detector searches inside each detected person's box,
which in our test found 66 faces on 73 frames against 49 for a whole-frame search; (2)
stored snapshots also pixelate the face band of every person, which hides side-on faces
the detector misses. The helmet area stays visible so an alert can be checked. Remaining
risk: a person the PPE model does not detect at all is not blurred.

**Consent and data.** Most of the 11 site videos were filmed on site by a civil engineer
we know, with the workers' consent. Two are third-party YouTube Shorts, used only for
this coursework and never redistributed. The videos and labels stay off the
public code repository (only code is published). The public SH17 dataset was used for
training under its CC BY-NC-SA 4.0 licence (non-commercial, with attribution), which
fits a university course project; a commercial deployment would need data with a licence
that allows it.

**Fairness and errors.**
- *False alarms* (an alert for a worker who is compliant) can make workers feel watched
  and blamed unfairly. We measured **0 false alarms in 120.6 s** of our videos after a
  2-second re-arm rule removed one duplicate alert. Two minutes of video cannot prove the
  target of fewer than 2 false alarms per hour; a longer site trial must check this.
- *Missed violations* are the bigger safety risk. On our own videos the deployed model
  finds only about 40% of missing helmets (recall 0.41), much lower than on the SH17
  test set (0.88). The system must not replace human safety checks.
- *Clothing.* Performance is weaker for distant or partly hidden workers, for coveralls
  (which our labelling rule counts as "no vest"), and for caps and scarves that look like
  helmets. Our own site frames were added to training so the model sees local clothing
  and sites, but the gap between SH17 and our videos is still large.
- *Skin tone.* We did not label skin tone, so we cannot show equal accuracy across skin
  tones; this is a gap, not a result. Two parts could differ: the PPE detector (it looks at
  the head and torso) and the face blur (face detectors are known to miss some faces more
  than others). Because a missed face is a privacy failure, stored snapshots also blur a
  fixed face band on every person, which does not depend on the face detector. Before real
  use, the safety officer should check a sample of alerts and snapshots across workers.

**Impact on workers.** Used well, it reduces head and visibility injuries by catching
lapses early. Used badly, it becomes constant surveillance. We recommend: workers are told
where cameras are and what is recorded; alerts go to the safety officer only, not to
management for performance reviews; monthly review of false-alarm rate and retention.

**Scaling.** One laptop handles one 1080p stream at about 12 fps (8-bit model). With 2 or
4 streams at once the total stays at about 11–13 fps (5.5 or 3 fps per camera), so more
cameras need one laptop each or fewer frames per second per camera. Privacy rules stay
the same: processing stays on site.
