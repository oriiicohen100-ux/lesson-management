import hashlib
import io
import json
import os
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime

import pandas as pd
import qrcode
import requests
import streamlit as st

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


# --- Backend Classes ---

class DatabaseManager:
    def __init__(self, db_path="classroom.db"):
        self.db_path = db_path
        self.init_tables()

    def _connect(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def init_tables(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    UNIQUE(email, session_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS comments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    author TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS polls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    options TEXT NOT NULL,
                    is_open INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS votes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    poll_id INTEGER NOT NULL,
                    choice TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (poll_id) REFERENCES polls(id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS hw_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    repo_url TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    individual_review TEXT NOT NULL,
                    anchor_comparison TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()

    def execute_query(self, sql, params=()):
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            return cur.fetchall()

    def execute_write(self, sql, params=()):
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur.lastrowid


class TokenManager:
    def __init__(self, secret_key="lesson-secret-key", interval_seconds=30):
        self.secret_key = secret_key
        self.interval_seconds = interval_seconds

    def get_current_token(self, session_id, timestamp=None):
        now = time.time() if timestamp is None else timestamp
        window = int(now // self.interval_seconds)
        raw = f"{self.secret_key}:{session_id}:{window}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:8]

    def validate_token(self, session_id, token, timestamp=None):
        if not token:
            return False
        now = time.time() if timestamp is None else timestamp
        clean_token = token.strip()
        current_valid = self.get_current_token(session_id, timestamp=now)
        previous_valid = self.get_current_token(
            session_id, timestamp=now - self.interval_seconds
        )
        return clean_token in (current_valid, previous_valid)

    def generate_qr_image(self, url):
        qr = qrcode.QRCode(box_size=8, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


class VisionCounter:
    def __init__(self, api_key="", model_name="gemini-3.5-flash-lite"):
        self.api_key = api_key
        self.model_name = model_name

    def count_students(self, image_bytes, mime_type="image/jpeg"):
        if not self.api_key:
            raise ValueError("Missing GEMINI_API_KEY.")
        if genai is None:
            raise ImportError("google-genai package is not installed.")

        client = genai.Client(api_key=self.api_key)
        prompt = (
            "Count the total number of people visible in this classroom photo. "
            "Do not identify anyone. Return only a single integer number."
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt,
            ],
        )
        match = re.search(r"\d+", response.text or "")
        if not match:
            raise ValueError(f"Unexpected model output: {response.text}")
        return int(match.group(0))

    def count_multiple_photos(self, images):
        per_photo = []
        for idx, (img_bytes, mime_type) in enumerate(images, start=1):
            count = self.count_students(img_bytes, mime_type=mime_type)
            per_photo.append({"photo": f"Photo {idx}", "count": count})
        max_count = max((item["count"] for item in per_photo), default=0)
        return {"per_photo": per_photo, "representative_count": max_count}


class AttendanceService:
    def __init__(self, db, token_mgr, tolerance=3):
        self.db = db
        self.token_mgr = token_mgr
        self.tolerance = tolerance

    def submit_checkin(self, name, email, session_id, token):
        clean_name = (name or "").strip()
        clean_email = (email or "").strip().lower()
        if not clean_name or not clean_email or "@" not in clean_email:
            return False, "Please enter a valid full name and email."
        if not self.token_mgr.validate_token(session_id, token):
            return False, "Expired QR code - please rescan."

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            self.db.execute_write(
                "INSERT INTO attendance (name, email, session_id, timestamp) VALUES (?, ?, ?, ?)",
                (clean_name, clean_email, session_id, now_str),
            )
            return True, "Attendance recorded."
        except sqlite3.IntegrityError:
            return False, "Already checked in for this session."

    def get_session_attendance(self, session_id):
        rows = self.db.execute_query(
            "SELECT name, email, timestamp FROM attendance WHERE session_id = ? ORDER BY id DESC",
            (session_id,),
        )
        return [{"Name": r[0], "Email": r[1], "Timestamp": r[2]} for r in rows]

    def verify_headcount(self, session_id, photo_count):
        rows = self.db.execute_query(
            "SELECT COUNT(*) FROM attendance WHERE session_id = ?",
            (session_id,),
        )
        check_ins = rows[0][0] if rows else 0
        diff = check_ins - photo_count
        if check_ins > photo_count + self.tolerance:
            status = "Warning"
            detail = f"Suspected remote check-ins: {check_ins} check-ins vs. {photo_count} in photo."
        else:
            status = "OK"
            detail = f"Counts align within tolerance (±{self.tolerance})."
        return {
            "check_ins": check_ins,
            "photo_count": photo_count,
            "diff": diff,
            "status": status,
            "detail": detail,
        }

    def export_csv(self, session_id):
        records = self.get_session_attendance(session_id)
        df = pd.DataFrame(records, columns=["Name", "Email", "Timestamp"])
        return df.to_csv(index=False).encode("utf-8-sig")


class QAService:
    def __init__(self, db):
        self.db = db

    def add_comment(self, author, message):
        clean_msg = (message or "").strip()
        if not clean_msg:
            raise ValueError("Message cannot be empty.")
        clean_author = (author or "").strip() or "Anonymous"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return self.db.execute_write(
            "INSERT INTO comments (author, message, created_at) VALUES (?, ?, ?)",
            (clean_author, clean_msg, now_str),
        )

    def get_comments(self):
        rows = self.db.execute_query(
            "SELECT id, author, message, created_at FROM comments ORDER BY id DESC"
        )
        return [
            {"id": r[0], "author": r[1], "message": r[2], "created_at": r[3]}
            for r in rows
        ]


class PollService:
    def __init__(self, db):
        self.db = db

    def create_poll(self, question, options):
        clean_q = (question or "").strip()
        clean_opts = [opt.strip() for opt in options if opt.strip()]
        if not clean_q or len(clean_opts) < 2:
            raise ValueError("Poll requires a question and at least 2 options.")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return self.db.execute_write(
            "INSERT INTO polls (question, options, is_open, created_at) VALUES (?, ?, 1, ?)",
            (clean_q, json.dumps(clean_opts, ensure_ascii=False), now_str),
        )

    def get_latest_poll(self):
        rows = self.db.execute_query(
            "SELECT id, question, options, is_open, created_at FROM polls ORDER BY id DESC LIMIT 1"
        )
        if not rows:
            return None
        r = rows[0]
        return {
            "id": r[0],
            "question": r[1],
            "options": json.loads(r[2]),
            "is_open": bool(r[3]),
            "created_at": r[4],
        }

    def submit_vote(self, poll_id, choice):
        rows = self.db.execute_query(
            "SELECT is_open FROM polls WHERE id = ?", (poll_id,)
        )
        if not rows or rows[0][0] != 1:
            return False
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.db.execute_write(
            "INSERT INTO votes (poll_id, choice, created_at) VALUES (?, ?, ?)",
            (poll_id, choice, now_str),
        )
        return True

    def get_results(self, poll_id):
        poll_rows = self.db.execute_query(
            "SELECT options FROM polls WHERE id = ?", (poll_id,)
        )
        if not poll_rows:
            return {}
        options = json.loads(poll_rows[0][0])
        counts = {opt: 0 for opt in options}
        vote_rows = self.db.execute_query(
            "SELECT choice, COUNT(*) FROM votes WHERE poll_id = ? GROUP BY choice",
            (poll_id,),
        )
        for choice, cnt in vote_rows:
            if choice in counts:
                counts[choice] = cnt
        return counts

    def close_poll(self, poll_id):
        self.db.execute_write("UPDATE polls SET is_open = 0 WHERE id = ?", (poll_id,))


class VideoSummarizer:
    def __init__(self, api_key="", model_name="gemini-3.5-flash-lite"):
        self.api_key = api_key
        self.model_name = model_name

    def summarize_lecture(self, media_bytes=None, mime_type=None, media_text_or_url=None):
        if not self.api_key:
            raise ValueError("Missing GEMINI_API_KEY.")
        if genai is None:
            raise ImportError("google-genai package is not installed.")
        if not media_bytes and not (media_text_or_url or "").strip():
            raise ValueError("Please upload a recording or provide a lecture URL/transcript.")

        client = genai.Client(api_key=self.api_key)
        prompt = (
            "Summarize this university lecture in clear, concise Hebrew bullet points. "
            "Keep English technical terms (such as SRS, API, GitHub, SQLite, OOP, HTTP) in English. "
            "Highlight key definitions, examples, and action items."
        )
        contents = []
        if media_bytes:
            contents.append(
                types.Part.from_bytes(data=media_bytes, mime_type=mime_type or "video/mp4")
            )
            contents.append(prompt)
        else:
            contents.append(f"{prompt}\n\nLecture source / transcript:\n{media_text_or_url.strip()}")

        response = client.models.generate_content(
            model=self.model_name,
            contents=contents,
        )
        return (response.text or "").strip()


class HomeworkReviewEngine:
    TEXT_EXTENSIONS = (".md", ".py", ".txt", ".java", ".cpp", ".hpp", ".c", ".h")

    def __init__(self, github_token="", gemini_api_key="", model_name="gemini-3.5-flash-lite"):
        self.github_token = github_token.strip()
        self.gemini_api_key = gemini_api_key.strip()
        self.model_name = model_name

    @staticmethod
    def sanitize_repo_url(url):
        clean = (url or "").strip().rstrip("/")
        if clean.endswith(".git"):
            clean = clean[:-4]
        match = re.search(r"github\.com/([^/]+)/([^/]+)", clean)
        if not match:
            raise ValueError(f"Invalid GitHub URL: {url}")
        return match.group(1), match.group(2)

    @staticmethod
    def normalize_url_key(url):
        owner, repo = HomeworkReviewEngine.sanitize_repo_url(url)
        return f"https://github.com/{owner.lower()}/{repo.lower()}"

    def fetch_repo_files(self, repo_url):
        owner, repo = self.sanitize_repo_url(repo_url)
        api_url = f"https://api.github.com/repos/{owner}/{repo}/contents"
        headers = {"Accept": "application/vnd.github+json"}
        if self.github_token:
            headers["Authorization"] = f"Bearer {self.github_token}"

        resp = requests.get(api_url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return {}, f"Skipped {repo_url} (GitHub HTTP {resp.status_code})"

        files = {}
        for item in resp.json():
            if item.get("type") == "file" and item["name"].lower().endswith(self.TEXT_EXTENSIONS):
                dl_url = item.get("download_url")
                if dl_url:
                    f_resp = requests.get(dl_url, headers=headers, timeout=15)
                    if f_resp.status_code == 200:
                        files[item["name"]] = f_resp.text
        return files, None

    @staticmethod
    def rank_common_files(submissions):
        counter = Counter()
        for files in submissions.values():
            for fname in files.keys():
                counter[fname] += 1
        return counter.most_common()

    def _call_gemini(self, prompt):
        if not self.gemini_api_key:
            raise ValueError("Missing GEMINI_API_KEY.")
        if genai is None:
            raise ImportError("google-genai package is not installed.")
        client = genai.Client(api_key=self.gemini_api_key)
        response = client.models.generate_content(model=self.model_name, contents=prompt)
        return (response.text or "").strip()

    def review_individual(self, file_name, student_id, content):
        prompt = (
            f"Review the following student submission file `{file_name}` (anonymized as {student_id}).\n"
            "Classify the submission tier on the first line as exactly one of: Top, Median, Basic.\n"
            "Then provide a brief structured summary (strengths, missing items, clarity).\n\n"
            f"--- FILE CONTENT ---\n{content}"
        )
        text = self._call_gemini(prompt)
        first_line = text.splitlines()[0] if text else "Median"
        tier = "Median"
        for candidate in ("Top", "Median", "Basic"):
            if candidate.lower() in first_line.lower():
                tier = candidate
                break
        return {"tier": tier, "summary": text}

    def compare_to_anchor(self, file_name, target_id, target_text, anchor_id, anchor_text):
        prompt = (
            f"Compare two anonymized submissions for `{file_name}`.\n"
            "Do NOT mention usernames or real names. Output:\n"
            "1. Two concrete strengths of the Target Submission.\n"
            "2. Two concrete areas to improve compared to the Class Anchor.\n"
            "3. A short relative verdict.\n\n"
            f"--- TARGET SUBMISSION ({target_id}) ---\n{target_text}\n\n"
            f"--- CLASS ANCHOR ({anchor_id}) ---\n{anchor_text}"
        )
        return self._call_gemini(prompt)

    def run_pipeline(self, repo_urls, db=None):
        submissions = {}
        url_map = {}
        warnings = []

        for idx, raw_url in enumerate(repo_urls, start=1):
            clean_raw = (raw_url or "").strip()
            if not clean_raw:
                continue
            student_id = f"Student_{idx}"
            try:
                norm_url = self.normalize_url_key(clean_raw)
                files, warn = self.fetch_repo_files(clean_raw)
                if warn:
                    warnings.append(warn)
                elif files:
                    submissions[student_id] = files
                    url_map[student_id] = norm_url
                else:
                    warnings.append(f"No readable text/code files in {clean_raw}")
            except Exception as err:
                warnings.append(f"Skipped {clean_raw}: {err}")

        if not submissions:
            return {"warnings": warnings, "common_files": [], "target_file": None, "results": []}

        common_files = self.rank_common_files(submissions)
        target_file = common_files[0][0]
        eligible = {sid: files[target_file] for sid, files in submissions.items() if target_file in files}

        # Stage 2: Individual Review — O(N)
        profiles = {}
        for sid, content in eligible.items():
            profiles[sid] = self.review_individual(target_file, sid, content)

        # Select Anchors
        tier_buckets = {"Top": [], "Median": [], "Basic": []}
        for sid, prof in profiles.items():
            tier_buckets[prof["tier"]].append(sid)

        all_sids = list(eligible.keys())
        top_anchor = (tier_buckets["Top"] or tier_buckets["Median"] or all_sids)[0]
        median_anchor = (tier_buckets["Median"] or all_sids)[0]

        # Stage 3: Anchor Comparison — O(N)
        results = []
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for sid, content in eligible.items():
            tier = profiles[sid]["tier"]
            anchor_sid = top_anchor if tier in ("Top", "Median") else median_anchor
            if anchor_sid == sid and len(all_sids) > 1:
                anchor_sid = next(other for other in all_sids if other != sid)

            if len(all_sids) == 1:
                comparison = "Only one valid submission was provided; peer anchor comparison skipped."
            else:
                comparison = self.compare_to_anchor(
                    target_file, sid, content, f"Anchor ({profiles[anchor_sid]['tier']})", eligible[anchor_sid]
                )

            record = {
                "student_id": sid,
                "repo_url": url_map[sid],
                "file_name": target_file,
                "tier": tier,
                "individual_review": profiles[sid]["summary"],
                "anchor_comparison": comparison,
                "created_at": now_str,
            }
            results.append(record)

            if db is not None:
                db.execute_write(
                    """
                    INSERT INTO hw_reviews
                        (student_id, repo_url, file_name, tier, individual_review, anchor_comparison, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["student_id"],
                        record["repo_url"],
                        record["file_name"],
                        record["tier"],
                        record["individual_review"],
                        record["anchor_comparison"],
                        record["created_at"],
                    ),
                )

        return {
            "warnings": warnings,
            "common_files": common_files,
            "target_file": target_file,
            "results": results,
        }


# --- Streamlit UI ---

def main():
    st.set_page_config(page_title="Lesson Management", layout="centered")

    db = DatabaseManager("classroom.db")
    token_mgr = TokenManager(secret_key=os.getenv("QR_SECRET", "lesson-secret-key"))
    attendance_svc = AttendanceService(db, token_mgr, tolerance=3)
    qa_svc = QAService(db)
    poll_svc = PollService(db)

    params = st.query_params
    url_token = params.get("token", "")
    url_session = params.get("session", "Lecture_1")
    default_role = 0 if url_token else 1

    with st.sidebar:
        st.header("Settings")
        role = st.radio("View Mode", ["Student", "Lecturer"], index=default_role)
        session_id = st.text_input("Session ID", value=url_session)

        base_url = "http://localhost:8501"
        gemini_key = ""
        github_pat = ""
        if role == "Lecturer":
            base_url = st.text_input("App Base URL (for QR)", value="http://localhost:8501")
            st.divider()
            st.caption("Session-only API Keys (not saved on server)")
            gemini_key = st.text_input(
                "Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password"
            )
            github_pat = st.text_input(
                "GitHub PAT (optional)", value=os.getenv("GITHUB_TOKEN", ""), type="password"
            )

    st.title("Lesson Management")

    if role == "Student":
        render_student_view(session_id, url_token, db, attendance_svc, qa_svc, poll_svc)
    else:
        render_lecturer_view(
            session_id, base_url, gemini_key, github_pat, db, token_mgr, attendance_svc, qa_svc, poll_svc
        )


def render_student_view(session_id, url_token, db, attendance_svc, qa_svc, poll_svc):
    tab_checkin, tab_qa, tab_poll, tab_hw = st.tabs(
        ["Check-In", "Q&A / Comments", "Quick Poll", "Homework Feedback"]
    )

    with tab_checkin:
        st.subheader("Attendance Check-In")
        with st.form("student_checkin_form", clear_on_submit=True):
            name = st.text_input("Full Name")
            email = st.text_input("Email Address")
            token = st.text_input("QR Token", value=url_token)
            if st.form_submit_button("Submit Attendance"):
                ok, msg = attendance_svc.submit_checkin(name, email, session_id, token)
                st.success(msg) if ok else st.error(msg)

    with tab_qa:
        st.subheader("Questions & Suggestions")
        with st.form("student_qa_form", clear_on_submit=True):
            author = st.text_input("Name (optional - leave blank for Anonymous)")
            message = st.text_area("Comment or Question")
            if st.form_submit_button("Send"):
                try:
                    qa_svc.add_comment(author, message)
                    st.success("Comment saved.")
                except ValueError as err:
                    st.error(str(err))

    with tab_poll:
        st.subheader("Active Poll")
        poll = poll_svc.get_latest_poll()
        if not poll:
            st.info("No polls available yet.")
        elif not poll["is_open"]:
            st.info(f"Poll is closed: {poll['question']}")
        else:
            st.write(f"**{poll['question']}**")
            choice = st.radio("Choose an option:", poll["options"], key=f"poll_{poll['id']}")
            if st.button("Vote"):
                if poll_svc.submit_vote(poll["id"], choice):
                    st.success("Vote recorded.")
                else:
                    st.error("Poll is closed.")

    with tab_hw:
        st.subheader("View Your Homework Review")
        st.caption("Enter your GitHub repository URL to see your anonymized peer-relative feedback.")
        student_repo = st.text_input("Your GitHub Repository URL", placeholder="https://github.com/user/repo")
        if st.button("Check Feedback"):
            try:
                norm_url = HomeworkReviewEngine.normalize_url_key(student_repo)
                rows = db.execute_query(
                    """
                    SELECT file_name, tier, individual_review, anchor_comparison, created_at
                    FROM hw_reviews WHERE repo_url = ? ORDER BY id DESC LIMIT 1
                    """,
                    (norm_url,),
                )
                if not rows:
                    st.info("No review published yet for this repository.")
                else:
                    file_name, tier, ind_rev, anchor_cmp, created_at = rows[0]
                    st.success(f"Reviewed File: `{file_name}` | Tier: **{tier}** ({created_at})")
                    st.markdown("#### Individual Review")
                    st.markdown(ind_rev)
                    st.markdown("#### Anonymized Class Anchor Comparison")
                    st.markdown(anchor_cmp)
            except ValueError as err:
                st.error(str(err))


def render_lecturer_view(
    session_id, base_url, gemini_key, github_pat, db, token_mgr, attendance_svc, qa_svc, poll_svc
):
    tab_att, tab_qa, tab_poll, tab_vid, tab_hw = st.tabs(
        ["Attendance & Counting", "Q&A Feed", "Quick Polls", "Lecture Summary", "Homework Review"]
    )

    with tab_att:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Rotating QR (30s)")
            current_token = token_mgr.get_current_token(session_id)
            qr_url = f"{base_url.rstrip('/')}/?session={session_id}&token={current_token}"
            qr_bytes = token_mgr.generate_qr_image(qr_url)
            st.image(qr_bytes, caption=f"Active Token: {current_token}")
            if st.button("Refresh QR"):
                st.rerun()

        with col2:
            st.subheader("Photo Student Counter")
            uploaded_files = st.file_uploader(
                "Upload class photo(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
            )
            if uploaded_files and st.button("Count with Gemini Vision"):
                counter = VisionCounter(api_key=gemini_key)
                images = [(f.getvalue(), f.type or "image/jpeg") for f in uploaded_files]
                try:
                    start = time.time()
                    result = counter.count_multiple_photos(images)
                    elapsed = time.time() - start
                    st.session_state["last_photo_count"] = result["representative_count"]
                    st.info(f"Counted {result['representative_count']} students in {elapsed:.2f}s.")
                    if len(result["per_photo"]) > 1:
                        st.table(result["per_photo"])
                except Exception as err:
                    st.error(f"Gemini counting failed: {err}")

            manual_count = st.number_input(
                "Verified / Manual Photo Count",
                min_value=0,
                value=int(st.session_state.get("last_photo_count", 0)),
            )
            if manual_count > 0:
                check = attendance_svc.verify_headcount(session_id, manual_count)
                if check["status"] == "OK":
                    st.success(f"{check['status']}: {check['detail']}")
                else:
                    st.warning(f"{check['status']}: {check['detail']}")

        st.divider()
        st.subheader(f"Live Attendance ({session_id})")
        records = attendance_svc.get_session_attendance(session_id)
        st.write(f"Total checked in: **{len(records)}**")
        if records:
            st.dataframe(pd.DataFrame(records), use_container_width=True)
            csv_bytes = attendance_svc.export_csv(session_id)
            st.download_button(
                label="Download CSV (Excel Hebrew)",
                data=csv_bytes,
                file_name=f"attendance_{session_id}.csv",
                mime="text/csv",
            )

    with tab_qa:
        st.subheader("Student Comments (Newest First)")
        if st.button("Refresh Comments"):
            st.rerun()
        comments = qa_svc.get_comments()
        if not comments:
            st.info("No comments yet.")
        for item in comments:
            st.markdown(f"**{item['author']}** ({item['created_at']}):  \n{item['message']}")
            st.divider()

    with tab_poll:
        st.subheader("Create Quick Poll")
        with st.form("create_poll_form", clear_on_submit=True):
            q_text = st.text_input("Question")
            opts_text = st.text_input("Options (comma-separated)", placeholder="Yes, No, Maybe")
            if st.form_submit_button("Launch Poll"):
                try:
                    opts = [o.strip() for o in opts_text.split(",")]
                    poll_svc.create_poll(q_text, opts)
                    st.success("Poll launched.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

        st.divider()
        st.subheader("Latest Poll Results")
        poll = poll_svc.get_latest_poll()
        if not poll:
            st.info("No polls created yet.")
        else:
            status_label = "Open" if poll["is_open"] else "Closed"
            st.write(f"**{poll['question']}** ({status_label})")
            results = poll_svc.get_results(poll["id"])
            st.write(f"Total votes: **{sum(results.values())}**")
            if results:
                chart_df = pd.DataFrame(
                    {"Votes": list(results.values())}, index=list(results.keys())
                )
                st.bar_chart(chart_df)
            col_r, col_c = st.columns(2)
            with col_r:
                if st.button("Refresh Results"):
                    st.rerun()
            with col_c:
                if poll["is_open"] and st.button("Close Poll"):
                    poll_svc.close_poll(poll["id"])
                    st.rerun()

    with tab_vid:
        st.subheader("Lecture Video Summary (Lecturer Only)")
        st.caption("Generates a Hebrew summary while keeping English technical terms.")
        media_file = st.file_uploader(
            "Upload lecture audio/video", type=["mp4", "mp3", "wav", "m4a"]
        )
        media_text_or_url = st.text_area(
            "Or paste a lecture URL / transcript", height=120
        )
        if st.button("Summarize with Gemini"):
            summarizer = VideoSummarizer(api_key=gemini_key)
            try:
                with st.spinner("Summarizing lecture..."):
                    summary = summarizer.summarize_lecture(
                        media_bytes=media_file.getvalue() if media_file else None,
                        mime_type=media_file.type if media_file else None,
                        media_text_or_url=media_text_or_url,
                    )
                st.markdown(summary)
                st.download_button(
                    "Download Summary (.md)",
                    data=summary.encode("utf-8"),
                    file_name=f"summary_{session_id}.md",
                    mime="text/markdown",
                )
            except Exception as err:
                st.error(f"Summarization failed: {err}")

    with tab_hw:
        st.subheader("Class-Wide Homework Review (Hybrid Anchor)")
        csv_file = st.file_uploader("Upload CSV with GitHub URLs", type=["csv"])
        manual_urls = st.text_area(
            "Or paste GitHub repository URLs (one per line)",
            placeholder="https://github.com/user1/repo\nhttps://github.com/user2/repo",
        )

        if st.button("Run Class Review"):
            repo_urls = []
            if csv_file is not None:
                df = pd.read_csv(csv_file)
                for col in df.columns:
                    for val in df[col].dropna().astype(str):
                        if "github.com/" in val:
                            repo_urls.append(val.strip())
            if manual_urls.strip():
                repo_urls.extend([line.strip() for line in manual_urls.splitlines() if line.strip()])

            if not repo_urls:
                st.error("Please upload a CSV or paste at least one GitHub repository URL.")
            else:
                engine = HomeworkReviewEngine(
                    github_token=github_pat, gemini_api_key=gemini_key
                )
                try:
                    with st.spinner(f"Analyzing {len(repo_urls)} repositories..."):
                        report = engine.run_pipeline(repo_urls, db=db)

                    for warn in report["warnings"]:
                        st.warning(warn)

                    if report["results"]:
                        st.success(
                            f"Reviewed {len(report['results'])} submissions on `{report['target_file']}` "
                            "(saved for students in Homework Feedback tab)."
                        )
                        summary_rows = [
                            {"Student": r["student_id"], "Repo": r["repo_url"], "Tier": r["tier"]}
                            for r in report["results"]
                        ]
                        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
                        for r in report["results"]:
                            with st.expander(f"{r['student_id']} ({r['tier']}) — {r['repo_url']}"):
                                st.markdown("**Individual Review**")
                                st.markdown(r["individual_review"])
                                st.markdown("**Anchor Comparison**")
                                st.markdown(r["anchor_comparison"])
                except Exception as err:
                    st.error(f"Homework review failed: {err}")


if __name__ == "__main__":
    main()
