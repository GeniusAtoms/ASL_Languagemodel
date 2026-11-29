"""ASL static-letter recognizer (webcam -> MediaPipe landmarks -> RandomForest).

pip install mediapipe==0.10.14 opencv-python scikit-learn numpy pandas pyttsx3
  python asl.py collect   # hold a letter key (a-z) to record samples; ESC quits
  python asl.py train     # trains + prints held-out accuracy
  python asl.py run       # live recognition and fingerspelled sentence assembly
"""
import sys, csv, time, pickle
from collections import deque, Counter
from difflib import get_close_matches
from pathlib import Path
import cv2, numpy as np, mediapipe as mp

PROJECT_DIR = Path(__file__).resolve().parent
DATA, MODEL = PROJECT_DIR / "data.csv", PROJECT_DIR / "asl_model.pkl"
mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils

COMMON_WORDS = (
    "hello hi thanks thank please yes no help who what where when why how "
    "i you we they he she me my your our name nice meet good morning "
    "afternoon evening sorry love friend family home work school today "
    "tomorrow understand know want need like water food bathroom"
).split()


def suggest_word(text):
    """Return likely completions for the word currently being fingerspelled."""
    if not text or text.endswith(" "):
        return ""
    word = text.rsplit(" ", 1)[-1].lower()
    if not word:
        return ""
    matches = get_close_matches(word, COMMON_WORDS, n=3, cutoff=0.72)
    return " / ".join(matches)


def speak_sentence(text):
    """Speak the completed sentence when pyttsx3 is installed."""
    if not text.strip():
        return "Nothing to say"
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        return "Speaking..."
    except ImportError:
        return "Install pyttsx3 to enable speech"
    except Exception as exc:
        return f"Speech unavailable: {exc}"


def features(res):
    """21 landmarks -> wrist-relative, scale-normalised 63-vector (None if no hand)."""
    if not res.multi_hand_landmarks:
        return None
    p = np.array([[l.x, l.y, l.z] for l in res.multi_hand_landmarks[0].landmark])
    p -= p[0]
    return (p / (np.abs(p).max() or 1)).flatten()


def stream():
    """Yield (mirrored frame, mediapipe result) until ESC."""
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6,
                        min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
            yield frame, res
    cap.release()
    cv2.destroyAllWindows()


def collect():
    session, counts = int(time.time()), Counter()
    new = not DATA.exists()
    with open(DATA, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["label", "session"] + [f"f{i}" for i in range(63)])
        for frame, res in stream():
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            x = features(res)
            if x is not None and 97 <= k <= 122:  # a-z held down
                w.writerow([chr(k).upper(), session, *x])
                counts[chr(k).upper()] += 1
            cv2.putText(frame, " ".join(f"{c}:{n}" for c, n in sorted(counts.items())),
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("collect", frame)


def prepare_images():
    """Extract MediaPipe hand landmarks from the ASL alphabet image folders."""
    train_dir = PROJECT_DIR / "asl_alphabet_train" / "asl_alphabet_train"
    if not train_dir.exists():
        raise SystemExit(f"Training image folder not found: {train_dir}")

    DATA.unlink(missing_ok=True)
    counts = Counter()
    skipped = 0
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    ) as hands, open(DATA, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "session"] + [f"f{i}" for i in range(63)])

        folders = sorted(p for p in train_dir.iterdir() if p.is_dir())
        for folder in folders:
            label = folder.name.upper()
            if label not in set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
                continue
            image_paths = sorted(folder.glob("*.[jp][pn][g]"))
            if len(image_paths) > 300:
                indices = np.linspace(0, len(image_paths) - 1, 300, dtype=int)
                image_paths = [image_paths[i] for i in indices]
            for image_index, image_path in enumerate(image_paths, start=1):
                frame = cv2.imread(str(image_path))
                if frame is None:
                    skipped += 1
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                x = features(res)
                if x is None:
                    skipped += 1
                    continue
                session = (image_index - 1) // 500
                w.writerow([label, f"train-{session}", *x])
                counts[label] += 1

    print(f"prepared {sum(counts.values())} samples; skipped {skipped}")
    print(" ", " ".join(f"{label}:{counts[label]}" for label in sorted(counts)))


def train():
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import classification_report
    if not DATA.exists() or DATA.stat().st_size == 0:
        raise SystemExit("No training data found. Run 'python ASL.py collect' first.")
    df = pd.read_csv(DATA)
    if df.empty:
        raise SystemExit("Training data is empty. Run 'python ASL.py prepare-images' or collect samples first.")
    X, y, g = df.iloc[:, 2:].values, df["label"].values, df["session"].values
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
    if len(set(g)) >= 2:  # split by recording session -> honest accuracy
        tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=0).split(X, y, g))
        clf.fit(X[tr], y[tr])
        print(classification_report(y[te], clf.predict(X[te])))
    else:
        print("WARNING: only 1 session recorded; accuracy can't be measured honestly. "
              "Record a second session (different time/lighting) to get a real test set.")
    clf.fit(X, y)  # final model on all data
    pickle.dump(clf, open(MODEL, "wb"))
    print("saved", MODEL)


def run():
    if not MODEL.exists():
        raise SystemExit("Model not found. Run 'python ASL.py collect', then 'python ASL.py train'.")
    with open(MODEL, "rb") as model_file:
        clf = pickle.load(model_file)
    recent, text = deque(maxlen=12), ""
    stable_letter, stable_frames, last_added = None, 0, None
    status = ""
    for frame, res in stream():
        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        if k == 32:
            text += " "
        if k == 8:
            text = text[:-1]
        if k == ord("c") or k == ord("C"):
            text = ""
            recent.clear()
            stable_letter = None
            stable_frames = 0
            last_added = None
            status = "Sentence cleared"
        if k == 13:
            status = speak_sentence(text)
        if (97 <= k <= 122 and k != ord("c")) or (65 <= k <= 90 and k != ord("C")):
            manual_letter = chr(k).upper()
            text += manual_letter
            last_added = manual_letter
            status = f"Added {manual_letter} manually"
        x = features(res)
        if x is None:
            recent.clear()
            stable_letter = None
            stable_frames = 0
            letter, conf = "-", 0.0
        else:
            p = clf.predict_proba([x])[0]
            letter, conf = clf.classes_[p.argmax()], p.max()
            recent.append(letter if conf > 0.45 else "?")
            top, n = Counter(recent).most_common(1)[0]
            if top != "?" and len(recent) >= 8 and n >= 8:
                if top == stable_letter:
                    stable_frames = min(stable_frames + 1, 12)
                else:
                    stable_letter = top
                    stable_frames = 1
                if stable_frames == 8 and top != last_added:
                    text += top
                    last_added = top
                    status = f"Added {top}"
            else:
                stable_letter = None
                stable_frames = 0

            if top != last_added:
                last_added = None
        cv2.putText(frame, f"Detected letter: {letter}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {conf:.0%}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, f"Sentence: {text}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        if stable_letter:
            cv2.putText(frame, f"Hold {stable_letter}: {stable_frames}/8",
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        suggestions = suggest_word(text)
        if suggestions:
            cv2.putText(frame, f"Word suggestions: {suggestions}", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, "A-Z=manual  SPACE=space  BACKSPACE=delete  C=clear  ENTER=speak  ESC=quit",
                    (10, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        if status:
            cv2.putText(frame, status, (10, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.imshow("ASL", frame)


if __name__ == "__main__":
    {"collect": collect, "prepare-images": prepare_images, "train": train, "run": run}.get(
        sys.argv[1] if len(sys.argv) > 1 else "",
        lambda: print(__doc__),
    )()