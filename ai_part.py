# -*- coding: utf-8 -*- 
"""
DocDoc AI 통합 서버
- AI 문서 검색 (test_search.py 기능)
- AI 문서 요약 (summarizer_gpt.py 기능)
- 포트: 8000
"""

import os, re, tempfile, requests, unicodedata, json, zipfile
import xml.etree.ElementTree as ET
from typing import Optional, List, Dict, Any, Tuple, Set
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv
import logging
import psycopg2
from psycopg2.extras import RealDictCursor

# OpenAI 클라이언트 (GMS)
from openai import OpenAI

# ========== .env 파일 로드 ==========
load_dotenv()

# ========== 로깅 설정 ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ========== 선택적 라이브러리 ==========
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("sklearn 없음 (백업 요약 불가)")

try:
    import camelot
    CAMELOT_AVAILABLE = True
except ImportError:
    CAMELOT_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("pdfplumber 없음 (PDF 지원 불가)")

try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    logger.warning("python-docx 없음 (DOCX 지원 불가)")

try:
    import openpyxl
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    logger.warning("openpyxl 없음 (Excel 지원 불가)")

try:
    import olefile
    OLEFILE_AVAILABLE = True
except ImportError:
    OLEFILE_AVAILABLE = False
    logger.warning("olefile 없음 (HWP 지원 불가)")

# ========================
# 설정
# ========================

# GMS API 설정
GMS_API_KEY = os.getenv("GMS_KEY", "")
GMS_MODEL = os.getenv("GMS_MODEL", os.getenv("AI_MODEL", "gpt-4o-mini"))
GMS_BASE_URL = os.getenv("GMS_BASE_URL", "https://gms.ssafy.io/gmsapi/api.openai.com/v1")

# OpenAI 클라이언트 (GMS)
client = OpenAI(
    api_key=GMS_API_KEY,
    base_url=GMS_BASE_URL
)

# DB 설정
DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD")
}

# 요약 설정
MAX_SUMMARY_LENGTH = 800  # 최초 요약 (한글 약 266~400자)
MAX_RESUMMARIZE_LENGTH = 2400  # 재요약 (한글 약 800~1200자)

logger.info(f"AI 모델: {GMS_MODEL}")
logger.info(f"GMS API 설정: {'✅' if GMS_API_KEY else '❌'}")

# ========================
# FastAPI 앱
# ========================

app = FastAPI(
    title="DocDoc AI Unified Server",
    description="AI 기반 문서 검색 + 요약 통합 서버",
    version="3.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================
# 모델 정의
# ========================

# 검색 관련
class SearchRequest(BaseModel):
    """검색 요청"""
    title: Optional[str] = Field(None, max_length=64, description="검색할 제목 (선택)")
    content: str = Field(..., min_length=5, description="검색할 내용 (필수, 최소 5글자)")
    department_id: int = Field(..., description="부서 ID (필수)")
    top_k: int = Field(10, ge=1, le=50, description="반환할 결과 수 (최대 50)")
    
    @validator('content')
    def validate_content(cls, v):
        if not v or not v.strip():
            raise ValueError('검색 내용을 입력해주세요.')
        if len(v.strip()) < 5:
            raise ValueError('검색 내용은 최소 5글자 이상 입력해주세요.')
        return v.strip()
    
    @validator('title')
    def validate_title(cls, v):
        if v:
            v = v.strip()
            if len(v) > 64:
                raise ValueError('제목은 64글자를 초과할 수 없습니다.')
            return v if v else None
        return None

class SearchResultItem(BaseModel):
    """검색 결과 항목"""
    node_id: int = Field(..., description="노드 ID", example=123)
    original_file_id: int = Field(..., description="원본 파일 ID", example=456)
    relevance_score: float = Field(..., description="관련도 점수 (0.0~1.0)", example=0.95)
    match_reason: str = Field(..., description="매칭 이유", example="검색 키워드와 정확히 일치하는 핵심 내용을 다루고 있음")
    file_title: str = Field(..., description="파일 제목", example="2024년 1분기 보고서.pdf")
    uploader: str = Field(..., description="업로더 이름", example="홍길동")
    department: str = Field(..., description="소속팀", example="기획팀")
    created_at: str = Field(..., description="생성 날짜", example="2024-01-15 10:30:00")
    file_size: int = Field(..., description="파일 용량 (bytes)", example=2048576)
    views: int = Field(..., description="조회수", example=42)
    category: str = Field(..., description="문서 카테고리", example="보고서")

class SearchResponse(BaseModel):
    """검색 응답"""
    success: bool = Field(..., description="성공 여부", example=True)
    results: List[SearchResultItem] = Field(..., description="검색 결과 목록")
    search_time_ms: float = Field(..., description="검색 소요 시간 (밀리초)", example=1234.56)
    total_documents_searched: int = Field(..., description="검색 대상 문서 수", example=50)

# 요약 관련
class SummarizeJob(BaseModel):
    file_url: str
    prompt: Optional[str] = None  # 재요약용 커스텀 프롬프트 (선택)

# ========================
# DB 연결
# ========================

def get_db_connection():
    """DB 연결"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        logger.error(f"DB 연결 실패: {e}")
        raise HTTPException(status_code=500, detail="데이터베이스 연결 실패")

# ========================
# 문서 요약 관련 함수들
# ========================

def _remove_emojis(text: str) -> str:
    """이모지 및 이모티콘 제거 - 강화 버전"""
    if not text:
        return text
    
    # 1단계: 포괄적인 이모지 유니코드 범위 제거
    emoji_pattern = re.compile(
        "["
        "\U0001F1E0-\U0001F1FF"  # 국기
        "\U0001F300-\U0001F5FF"  # 기호 & 픽토그램 (📈📊🌍🛢️ 등)
        "\U0001F600-\U0001F64F"  # 감정 표현
        "\U0001F680-\U0001F6FF"  # 교통 & 지도
        "\U0001F700-\U0001F77F"  # 연금술 기호
        "\U0001F780-\U0001F7FF"  # 기하학 도형
        "\U0001F800-\U0001F8FF"  # 보충 화살표-C
        "\U0001F900-\U0001F9FF"  # 보충 기호 및 픽토그램
        "\U0001FA00-\U0001FA6F"  # 확장 기호-A
        "\U0001FA70-\U0001FAFF"  # 확장 기호-B
        "\U00002600-\U000026FF"  # 기타 기호 (⭐☀️ 등)
        "\U00002700-\U000027BF"  # 딩뱃
        "\U0001F004-\U0001F0CF"  # 게임 타일
        "\U0001F170-\U0001F251"  # 둘러싸인 문자
        "\U00002300-\U000023FF"  # 기술 기호
        "\U00002B50-\U00002B55"  # 별 및 기타
        "\U0000231A-\U0000231B"  # 시계
        "\U000025AA-\U000025AB"  # 사각형
        "\U000025B6-\U000025C0"  # 삼각형
        "\U000025FB-\U000025FE"  # 사각형
        "\U00002934-\U00002935"  # 화살표
        "\U000021AA-\U000021AA"  # 화살표
        "\U0001F191-\U0001F19A"  # 둘러싸인 문자
        "]+",
        flags=re.UNICODE
    )
    text = emoji_pattern.sub('', text)
    
    # 2단계: 개별 이모지 문자들 (패턴으로 잡히지 않는 것들)
    individual_emojis = [
        '📈', '📊', '💵', '🌍', '🛢️', '📉', '💰', '💸', '💴', '💶', '💷',
        '✅', '❌', '⭐', '✓', '✔', '✖', '●', '○', '◆', '◇', '■', '□',
        '▪', '▫', '▶', '◀', '▲', '▼', '△', '▽', '⬆', '⬇', '➡', '⬅',
        '♥', '♡', '❤', '💙', '💚', '💛', '💜', '🧡', '🖤', '🤍', '🤎',
        '💔', '❣', '💕', '💞', '💓', '💗', '💖', '💘', '💝',
        '😊', '😃', '😄', '😁', '😆', '😅', '🤣', '😂', '🙂', '🙃',
        '😉', '😌', '😍', '🥰', '😘', '😗', '😙', '😚', '😋', '😛',
        '👍', '👎', '👏', '🙌', '👌', '✊', '✌', '🤞', '🤝', '🙏',
        '🔥', '⚡', '✨', '💫', '⭐', '🌟', '💥', '🎉', '🎊', '🎈',
    ]
    for emoji in individual_emojis:
        text = text.replace(emoji, '')
    
    # 3단계: variation selector와 zero-width joiner 제거
    text = text.replace('\uFE0F', '')  # Variation Selector-16
    text = text.replace('\uFE0E', '')  # Variation Selector-15
    text = text.replace('\u200D', '')  # Zero Width Joiner
    
    # 4단계: 텍스트 이모티콘 패턴 제거
    emoticon_patterns = [
        r'[:;=8][oO\-\'^]?[D\)\]\(\[pPdD/\\|3]',  # :), :(, :D, ;), =), 8), etc.
        r'[D\)\]\(\[pPdD/\\|3][oO\-\'^]?[:;=8]',  # 역방향
        r'[oO][_\-]?[oO]',  # o_o, O_O
        r'[><]?[;:=][oO\-\'^]*[(){}[\]|/\\DPdp]',  # 변형들
    ]
    for pattern in emoticon_patterns:
        text = re.sub(pattern, '', text)
    
    # 5단계: 남은 공백 정리
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def _filter_emoji_requests(prompt: str) -> str:
    """커스텀 프롬프트에서 이모지/이모티콘 요청 필터링"""
    if not prompt:
        return prompt
    
    # 이모지/이모티콘 관련 키워드 패턴
    emoji_request_patterns = [
        # 명시적 요청 - 기본형
        (r'이모[지티]?콘?\s*(을|를)?\s*(넣|추가|포함|사용)(어|해|하여|하고)(서|줘|주세요)?\.?', ''),
        (r'이모[지티]?콘?\s+(으?로|과|와)\s*', ''),
        (r'이모[지티]?콘?\s*써(서|줘|주세요)?\.?', ''),
        (r'이모[지티]?콘?\s+활용(해|하여|하고)(서|줘|주세요)?\.?', ''),
        # 영어
        (r'with\s+emoji(s)?\.?', ''),
        (r'add\s+emoji(s)?\.?', ''),
        (r'use\s+emoji(s)?\.?', ''),
        (r'include\s+emoji(s)?\.?', ''),
        (r'emoji(s)?\s+included\.?', ''),
        # 간접 표현
        (r'귀엽게\.?', ''),
        (r'재미있게\.?', ''),
        (r'친근하게\.?', ''),
        (r'감성적으로\.?', ''),
    ]
    
    filtered = prompt
    for pattern, replacement in emoji_request_patterns:
        filtered = re.sub(pattern, replacement, filtered, flags=re.IGNORECASE)
    
    # 연속된 공백과 문장부호 정리
    filtered = re.sub(r'\s+', ' ', filtered)
    filtered = re.sub(r'\s*\.\s*$', '.', filtered)  # 끝의 점 정리
    filtered = filtered.strip()
    
    # 만약 전체가 제거되었거나 너무 짧으면 기본 메시지
    if not filtered or len(filtered) < 3:
        return "간단하게 요약해줘."
    
    return filtered

def _preclean_text(text: str) -> str:
    """텍스트 정규화 및 정리"""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace('\u200b', '').replace('\u200c', '').replace('\u200d', '')
    t = t.replace('\ufeff', '').replace('\u00ad', '')
    t = re.sub(r"[\u2500-\u257F\u25A0-\u25FF\u2190-\u21FF➡→←↓↑]", " ", t)
    t = re.sub(r"[•\[\]<>※▪▶◀■□=]+", " ", t)
    t = re.sub(r"\t+", " ", t)
    t = re.sub(r"(\d+\.)([가-힣A-Za-z])", r"\1 \2", t)
    t = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return '\n'.join(line.strip() for line in t.split('\n')).strip()

def _extract_important_terms(text: str) -> Set[str]:
    """영문 약어, 기술용어 등 중요 용어 추출"""
    terms = set()
    terms.update(re.findall(r'\b[A-Z]{2,}(?:-\d+)?\b', text))
    terms.update(re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', text))
    terms.update(re.findall(r'\b[A-Za-z]+\.[a-z]+\b', text))
    terms.update(re.findall(r'\b[A-Z][a-zA-Z]*(?:-[A-Z]?[a-zA-Z]+)+\b', text))
    terms.update(re.findall(r'\b[A-Za-z]+\d+\b', text))
    terms.update(re.findall(r'v(?:er(?:sion)?\.?)?\s*\d+\.\d+(?:\.\d+)?', text, re.IGNORECASE))
    return {t.strip() for t in terms if 2 <= len(t.strip()) <= 50 and not t.strip().isdigit()}

def _fix_corrupted_terms(summary: str, original_terms: Set[str]) -> str:
    """요약 과정에서 깨진 용어 복원"""
    if not original_terms:
        return summary
    
    for term in sorted(original_terms, key=len, reverse=True):
        if term in summary:
            continue
        
        patterns = []
        if '.' in term:
            patterns.append(term.replace('.', ''))
        if '-' in term:
            patterns.append(term.replace('-', ''))
        if ' ' in term:
            patterns.append(term.replace(' ', ''))
        patterns.extend([term.lower(), term.upper()])
        
        for pattern in patterns:
            if pattern != term and pattern in summary:
                summary = summary.replace(pattern, term)
                break
    
    return summary

def _table_meaningful(rows: List[List[str]]) -> bool:
    """표가 유의미한지 확인"""
    if len(rows) < 2:
        return False
    col_count = max(len(row) for row in rows) if rows else 0
    if col_count < 2:
        return False
    text_cells = sum(1 for row in rows for cell in row if cell and cell.strip())
    return text_cells >= 3

def _summarize_table(table_text: str) -> str:
    """표를 1문장으로 요약"""
    lines = [line.strip() for line in table_text.split('\n') if line.strip()]
    if not lines:
        return "(빈 표)"
    
    header = lines[0] if lines else ""
    row_count = len(lines) - 1
    
    if row_count <= 0:
        return f"헤더: {header}"
    
    return f"{header} 등 {row_count}개 항목"

def classify_document_category_fallback(text: str) -> str:
    """키워드 기반 백업 분류"""
    text_lower = text.lower()
    
    official_score = sum(1 for kw in ['공문', '공고', '발신', '수신', '시행', '기안', '결재', 
                                      '준공', '인가', '승인', '고시'] 
                         if kw in text_lower)
    
    proposal_score = sum(1 for kw in ['기획', '제안', '전략', '목표', '계획', '명세서', 
                                      'technical', '아키텍처', '스펙'] 
                         if kw in text_lower)
    
    report_score = sum(1 for kw in ['보고', '분석', '결과', '현황', '조사', '평가', '결론'] 
                       if kw in text_lower)
    
    scores = {'공문서': official_score, '기획서': proposal_score, '보고서': report_score}
    max_score = max(scores.values())
    
    if max_score < 2:
        return '기타'
    
    for cat, score in scores.items():
        if score == max_score:
            return cat
    return '기타'

def _download_if_needed(file_url: str) -> str:
    """파일 다운로드"""
    normalized_path = file_url.replace('\\', '/')
    
    if re.match(r'^[A-Za-z]:', normalized_path):
        raise HTTPException(status_code=403, detail="로컬 파일 접근 불가")
    
    if os.path.exists(file_url):
        return file_url
    if os.path.exists(normalized_path):
        return normalized_path
    
    if file_url.startswith("file://"):
        p = file_url[7:].replace('\\', '/')
        if os.path.exists(p): 
            return p
        raise HTTPException(status_code=404, detail=f"파일 없음: {p}")
    
    if file_url.startswith(("http://", "https://")):
        try:
            resp = requests.get(file_url, timeout=20)
            if resp.status_code != 200:
                raise HTTPException(status_code=400, detail="다운로드 실패")
            
            import urllib.parse
            parsed_url = urllib.parse.urlparse(file_url)
            clean_path = parsed_url.path
            file_ext = os.path.splitext(clean_path)[1]
            
            fd, tmp = tempfile.mkstemp(suffix=file_ext)
            with os.fdopen(fd, "wb") as f: 
                f.write(resp.content)
            return tmp
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"다운로드 오류: {e}")
    
    raise HTTPException(status_code=400, detail="지원하지 않는 URL 형식")

def extract_text_from_upload(file_path: str) -> Tuple[str, List[str]]:
    """파일에서 텍스트와 표 추출"""
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.pdf':
        return _extract_pdf(file_path)
    elif ext in ['.docx', '.doc']:
        return _extract_docx(file_path)
    elif ext in ['.xlsx', '.xls']:
        return _extract_excel(file_path)
    elif ext == '.hwp':
        return _extract_hwp(file_path)
    elif ext == '.hwpx':
        return _extract_hwpx(file_path)
    elif ext == '.txt':
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        return _preclean_text(text), []
    else:
        raise HTTPException(status_code=400, detail=f"지원하지 않는 파일 형식: {ext}")

def _extract_pdf(file_path: str) -> Tuple[str, List[str]]:
    """PDF 텍스트 추출"""
    if not PDFPLUMBER_AVAILABLE:
        raise HTTPException(status_code=500, detail="PDF 라이브러리 없음")
    
    import pdfplumber
    text_parts = []
    tables = []
    
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
            
            page_tables = page.extract_tables()
            if page_tables:
                for table in page_tables:
                    if _table_meaningful(table):
                        table_text = '\n'.join([' | '.join(str(cell) if cell else '' for cell in row) for row in table])
                        tables.append(table_text)
    
    full_text = '\n\n'.join(text_parts)
    return _preclean_text(full_text), tables

def _extract_docx(file_path: str) -> Tuple[str, List[str]]:
    """DOCX 텍스트 추출"""
    if not DOCX_AVAILABLE:
        raise HTTPException(status_code=500, detail="DOCX 라이브러리 없음")
    
    import docx
    doc = docx.Document(file_path)
    
    text_parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)
    
    tables = []
    for table in doc.tables:
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        if _table_meaningful(rows):
            table_text = '\n'.join([' | '.join(row) for row in rows])
            tables.append(table_text)
    
    full_text = '\n'.join(text_parts)
    return _preclean_text(full_text), tables

def _extract_excel(file_path: str) -> Tuple[str, List[str]]:
    """Excel 텍스트 추출"""
    if not OPENPYXL_AVAILABLE:
        raise HTTPException(status_code=500, detail="Excel 라이브러리 없음")
    
    import openpyxl
    wb = openpyxl.load_workbook(file_path, data_only=True)
    
    text_parts = []
    tables = []
    
    for sheet in wb.worksheets:
        rows = []
        for row in sheet.iter_rows(values_only=True):
            row_data = [str(cell) if cell is not None else '' for cell in row]
            if any(cell.strip() for cell in row_data):
                rows.append(row_data)
        
        if _table_meaningful(rows):
            table_text = '\n'.join([' | '.join(row) for row in rows])
            tables.append(f"[시트: {sheet.title}]\n{table_text}")
    
    if tables:
        text_parts.extend(tables)
    
    return _preclean_text('\n\n'.join(text_parts)), []

def _extract_hwp(file_path: str) -> Tuple[str, List[str]]:
    """HWP 텍스트 추출"""
    if not OLEFILE_AVAILABLE:
        raise HTTPException(status_code=500, detail="HWP 라이브러리 없음")
    
    import olefile
    with olefile.OleFileIO(file_path) as ole:
        if ole.exists('PrvText'):
            text = ole.openstream('PrvText').read().decode('utf-16', errors='ignore')
            return _preclean_text(text), []
    
    return "", []

def _extract_hwpx(file_path: str) -> Tuple[str, List[str]]:
    """HWPX 텍스트 추출"""
    text_parts = []
    tables = []
    
    with zipfile.ZipFile(file_path, 'r') as z:
        for name in z.namelist():
            if name.startswith('Contents/section') and name.endswith('.xml'):
                with z.open(name) as f:
                    tree = ET.parse(f)
                    root = tree.getroot()
                    
                    for text_elem in root.iter():
                        if text_elem.text and text_elem.text.strip():
                            text_parts.append(text_elem.text.strip())
    
    return _preclean_text(' '.join(text_parts)), tables

# ========================
# AI 검색 엔진
# ========================

class AISearchEngine:
    """AI 기반 문서 유사도 검색"""
    
    def __init__(self, openai_client: OpenAI, model: str):
        self.client = openai_client
        self.model = model
    
    def search_documents(
        self,
        query_title: Optional[str],
        query_content: str,
        department_id: int,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """AI 기반 문서 검색"""
        start_time = datetime.now()
        
        # DB에서 문서 가져오기
        documents = self._fetch_documents_from_db(department_id)
        
        if not documents:
            return {
                "results": [],
                "search_time_ms": 0,
                "total_documents_searched": 0
            }
        
        logger.info(f"검색 대상 문서: {len(documents)}개")
        
        # AI에게 유사도 판단 요청
        results = self._ask_ai_for_relevance(
            query_title=query_title,
            query_content=query_content,
            documents=documents,
            top_k=top_k
        )
        
        search_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(f"검색 완료: {len(results)}개 결과 반환, 소요 시간: {search_time:.2f}ms")
        
        return {
            "results": results,
            "search_time_ms": search_time,
            "total_documents_searched": len(documents)
        }
    
    def _fetch_documents_from_db(self, department_id: int) -> List[Dict]:
        """DB에서 문서 목록 조회"""
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            query = """
                SELECT 
                    n.id as node_id,
                    n.title as node_title,
                    n.created_at,
                    of.id as original_file_id,
                    of.original_text,
                    of.type as file_type,
                    of.size,
                    of.views,
                    u.name as author_name,
                    d.department_name,
                    dc.category as document_category
                FROM nodes n
                INNER JOIN original_files of ON n.id = of.node_id
                LEFT JOIN users u ON n.user_id = u.id
                LEFT JOIN departments d ON n.departments_id = d.id
                LEFT JOIN origin_category_map ocm ON of.id = ocm.original_id
                LEFT JOIN document_categories dc ON ocm.category_id = dc.id
                WHERE n.is_folder = false 
                  AND n.deleted_at IS NULL
                  AND of.original_text IS NOT NULL
                  AND of.original_text != ''
                  AND n.departments_id = %s
                ORDER BY of.created_at DESC 
                LIMIT 100
            """
            
            cursor.execute(query, (department_id,))
            documents = cursor.fetchall()
            
            return [dict(doc) for doc in documents]
            
        except Exception as e:
            logger.error(f"DB 조회 실패: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="문서 조회 중 오류 발생")
        finally:
            cursor.close()
            conn.close()
    
    def _ask_ai_for_relevance(
        self,
        query_title: Optional[str],
        query_content: str,
        documents: List[Dict],
        top_k: int
    ) -> List[Dict]:
        """AI에게 유사도 판단 요청"""
        
        prompt = self._build_search_prompt(query_title, query_content, documents, top_k)
        
        # 빠른 조회를 위한 문서 매핑 (node_id -> document)
        doc_map = {doc['node_id']: doc for doc in documents}
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """당신은 문서 검색 전문가입니다. 사용자의 검색 의도를 정확히 파악하여 가장 관련성 높은 문서를 찾아주세요.

**출력 제약 사항 (최우선 규칙):**
1. 이모지 절대 금지: 🏭📊🌐✅❌⭐♥😊👍🔄📅 등
2. 이모티콘 절대 금지: :) :( :D ;) =) 등
3. 특수 기호 금지: ✓ ✔ ● ○ ▪ ▶ ◀ 등
4. 허용 문자: 한글, 영문, 숫자, 마침표(.), 쉼표(,), 공백만 사용
5. match_reason에 특히 주의하여 순수 텍스트만 사용"""
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,  # 낮은 temperature로 이모지 사용 억제
                response_format={"type": "json_object"}
            )
            
            result_text = response.choices[0].message.content
            result_json = json.loads(result_text)
            
            results = result_json.get("results", [])
            
            validated_results = []
            for r in results[:top_k]:
                try:
                    node_id = int(r["node_id"])
                    doc = doc_map.get(node_id)
                    
                    if not doc:
                        logger.warning(f"문서를 찾을 수 없음: node_id={node_id}")
                        continue
                    
                    # match_reason에서 이모지 제거
                    match_reason = _remove_emojis(str(r["match_reason"]))
                    
                    validated_results.append({
                        "node_id": node_id,
                        "original_file_id": int(r["original_file_id"]),
                        "relevance_score": float(r["relevance_score"]),
                        "match_reason": match_reason,
                        "file_title": doc.get('node_title', '제목 없음'),
                        "uploader": doc.get('author_name', '알 수 없음'),
                        "department": doc.get('department_name', '알 수 없음'),
                        "created_at": str(doc.get('created_at', '')),
                        "file_size": int(doc.get('size', 0)),
                        "views": int(doc.get('views', 0)),
                        "category": doc.get('document_category', '기타')
                    })
                except (KeyError, ValueError) as e:
                    logger.warning(f"결과 파싱 실패: {e}, 데이터: {r}")
                    continue
            
            return validated_results
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON 파싱 실패: {e}")
            raise HTTPException(status_code=500, detail="AI 응답 파싱 실패")
        except Exception as e:
            logger.error(f"AI 호출 실패: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"AI 검색 중 오류 발생: {str(e)}")
    
    def _build_search_prompt(
        self,
        query_title: Optional[str],
        query_content: str,
        documents: List[Dict],
        top_k: int
    ) -> str:
        """AI에게 보낼 프롬프트 생성"""
        
        search_query = f"**검색 내용:** {query_content}"
        if query_title:
            search_query = f"**검색 제목:** {query_title}\n" + search_query
        
        doc_list = []
        for doc in documents:
            original_text = doc.get('original_text', '')
            content_preview = original_text[:400] if original_text else "(내용 없음)"
            
            doc_list.append({
                "node_id": doc['node_id'],
                "original_file_id": doc['original_file_id'],
                "title": doc['node_title'],
                "content_preview": content_preview,
            })
        
        prompt = f"""
# 문서 검색 요청

## 사용자의 검색 쿼리
{search_query}

---

## 검색 대상 문서 목록 (총 {len(documents)}개)

```json
{json.dumps(doc_list, ensure_ascii=False, indent=2)}
```

---

## 작업 지시

1. **검색 의도 파악**: 사용자가 정확히 무엇을 찾고 있는지 이해하세요.

2. **관련성 판단**: 각 문서가 검색 쿼리와 얼마나 관련이 있는지 평가하세요.
   - 제목과 내용 모두 고려
   - 문서의 주제, 목적, 핵심 내용 분석
   
3. **점수 부여** (0.0 ~ 1.0):
   - **0.9~1.0**: 정확히 일치, 사용자가 찾는 내용
   - **0.7~0.9**: 매우 관련 있음, 주제가 일치
   - **0.5~0.7**: 관련 있음, 부분적으로 관련
   - **0.5 미만**: 관련성 낮음 (선택하지 마세요)

4. **상위 {top_k}개 선택**: 관련성이 가장 높은 문서만 선택하세요.

5. **이유 설명**: 각 문서가 왜 관련 있는지 한 문장으로 설명하세요.

---

## 응답 형식 (반드시 JSON으로만 응답)

**중요: node_id와 original_file_id만 정확히 반환하세요. 다른 메타데이터(제목, 업로더 등)는 시스템이 자동으로 추가합니다.**

```json
{{
  "results": [
    {{
      "node_id": 123,
      "original_file_id": 456,
      "relevance_score": 0.95,
      "match_reason": "검색 키워드와 정확히 일치하는 핵심 내용을 다루고 있음"
    }}
  ]
}}
```

## 중요 규칙
- 반드시 관련성 높은 순서로 정렬
- 최대 {top_k}개만 반환
- 점수 0.5 미만은 제외
- JSON 외의 다른 텍스트 포함 금지
- **node_id와 original_file_id는 위 문서 목록에서 정확히 복사**
- **이모지, 이모티콘 절대 사용 금지** (match_reason에서 특히 주의)
- 허용 문자: 한글, 영문, 숫자, 마침표(.), 쉼표(,), 공백만 사용
- 4개 필드만 반환: node_id, original_file_id, relevance_score, match_reason
"""
        
        return prompt

# ========================
# AI 요약 엔진
# ========================

class GPTSummarizer:
    """GPT 기반 문서 요약"""
    
    def __init__(self):
        self.client = client
        self.model = GMS_MODEL
    
    def summarize(self, text: str, tables: List[str], custom_prompt: Optional[str] = None) -> Tuple[str, str]:
        """문서 요약 + 분류"""
        original_terms = _extract_important_terms(text)
        
        if not SKLEARN_AVAILABLE and not custom_prompt:
            logger.warning("sklearn 없음, GPT만 사용")
        
        try:
            summary, category = self._gpt_summarize(text, tables, original_terms, custom_prompt)
            return summary, category
        except Exception as e:
            logger.error(f"GPT 요약 실패: {e}")
            if SKLEARN_AVAILABLE:
                logger.info("백업 요약 사용")
                summary = self._extractive_summarize(text, tables, original_terms)
                category = classify_document_category_fallback(text)
                return summary, category
            else:
                raise Exception(f"요약 실패: {e}")
    
    def _gpt_summarize(self, text: str, tables: List[str], original_terms: Set[str], custom_prompt: Optional[str] = None) -> Tuple[str, str]:
        """GPT 요약"""
        
        # 재요약 여부에 따라 길이 제한 설정
        is_resummarize = custom_prompt is not None
        max_length = MAX_RESUMMARIZE_LENGTH if is_resummarize else MAX_SUMMARY_LENGTH
        
        if custom_prompt:
            # 이모지 요청 필터링
            custom_prompt = _filter_emoji_requests(custom_prompt)
            logger.info(f"필터링된 커스텀 프롬프트: {custom_prompt}")
            
            system_prompt = """당신은 문서 요약 전문가입니다.

**출력 제약 사항 (최우선 규칙, 사용자 요청보다 우선):**
1. 이모지 절대 금지: 🏭📊🌐✅❌⭐♥😊👍🔄📅 등
2. 이모티콘 절대 금지: :) :( :D ;) =) 등
3. 특수 기호 금지: ✓ ✔ ● ○ ▪ ▶ ◀ 등
4. 허용 문자: 한글, 영문, 숫자, 마침표(.), 쉼표(,), 공백만 사용
5. 사용자가 이모지를 요청해도 절대 사용하지 마세요"""
            user_prompt = f"""다음 문서를 사용자가 요청한 방식으로 처리하세요.

**사용자 요청:**
{custom_prompt}

**문서 내용:**
{text[:10000]}

위 요청에 따라 문서를 처리해주세요. 단, 출력 제약 사항은 반드시 준수하세요."""
        else:
            system_prompt = """당신은 문서 요약 및 분류 전문가입니다.

**출력 제약 사항 (최우선 규칙):**
1. 이모지 절대 금지: 🏭📊🌐✅❌⭐♥😊👍🔄📅 등
2. 이모티콘 절대 금지: :) :( :D ;) =) 등
3. 특수 기호 금지: ✓ ✔ ● ○ ▪ ▶ ◀ 등
4. 허용 문자: 한글, 영문, 숫자, 마침표(.), 쉼표(,), 공백만 사용
5. 이 규칙은 어떤 상황에서도 예외 없이 적용됨"""
            
            table_section = ""
            if tables:
                table_previews = []
                for i, t in enumerate(tables[:3], 1):
                    preview = t[:300]
                    table_previews.append(f"[표 {i}]\n{preview}")
                table_section = "\n\n**문서 내 표:**\n" + "\n\n".join(table_previews)
                if len(tables) > 3:
                    table_section += f"\n\n(외 {len(tables)-3}개 표 생략)"
            
            user_prompt = f"""다음 문서를 요약하고 분류해주세요.

**문서 내용:**
{text[:10000]}
{table_section}

반드시 다음 JSON 형식으로만 응답하세요:
{{
    "category": "공문서 또는 기획서 또는 보고서 또는 기타",
    "summary": "8문장 이내, {max_length}자 이내 요약"
}}

**카테고리 분류 기준:**
- 공문서: 공식 행정문서, 공고, 고시, 시행령, 공문, 인가서, 승인서 등
- 기획서: 사업계획, 업무계획, 제안서, 전략문서, 추진계획, 기술명세서 등
- 보고서: 분석보고서, 결과보고, 현황보고, 조사보고, 평가보고 등
- 기타: 위 3가지에 명확히 해당하지 않는 모든 문서

**요약 작성 기준:**
1. 문서의 핵심 내용과 목적
2. 주요 항목이나 필드
3. 데이터 범위나 구조
4. 특이사항

**절대 금지 사항:**
응답에 이모지나 이모티콘을 포함하지 마세요. 한글, 영문, 숫자, 마침표, 쉼표만 사용하세요.
예시 - 금지: 🏭, 📊, 🌐, ✅, :), :(
예시 - 허용: 한국수출 단지의 용도별 구역이 변경됩니다."""
        
        max_tokens_value = 3000 if custom_prompt else 1200
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # 낮은 temperature로 이모지 사용 억제
                max_tokens=max_tokens_value
            )
            
            result_text = response.choices[0].message.content.strip()
            # 이모지 제거
            result_text = _remove_emojis(result_text)
            
            # 커스텀 프롬프트 사용 시
            if custom_prompt:
                logger.info("커스텀 프롬프트 사용 - 사용자 입력을 반영")
                summary = result_text
                summary = _remove_emojis(summary)  # 이모지 제거 (보험용)
                category = classify_document_category_fallback(text)
                summary = _fix_corrupted_terms(summary, original_terms)
                
                # 재요약은 더 긴 길이 허용
                if len(summary) > max_length:
                    summary = summary[:max_length] + "..."
                
                # 최종 이모지 제거 (다시 한번 확인)
                summary = _remove_emojis(summary)
                logger.info(f"백업 분류: {category}, 요약 길이: {len(summary)}자 (최대 {max_length}자)")
                return summary, category
            
            # 기본 프롬프트: JSON 파싱
            result_text = result_text.replace("```json", "").replace("```", "").strip()
            result = json.loads(result_text)
            
            category = result.get("category", "기타")
            summary = result.get("summary", "")
            
            # 이모지 제거 (보험용)
            category = _remove_emojis(category)
            summary = _remove_emojis(summary)
            
            valid_categories = ["공문서", "기획서", "보고서", "기타"]
            if category not in valid_categories:
                logger.warning(f"잘못된 카테고리: {category} → 기타로 변경")
                category = "기타"
            
            summary = _fix_corrupted_terms(summary, original_terms)
            
            if len(summary) > max_length:
                summary = summary[:max_length] + "..."
            
            # 최종 이모지 제거 (다시 한번 확인)
            summary = _remove_emojis(summary)
            category = _remove_emojis(category)
            
            logger.info(f"GPT 분류: {category}")
            return summary, category
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON 파싱 실패: {e}")
            summary = result_text[:MAX_SUMMARY_LENGTH] if result_text else text[:MAX_SUMMARY_LENGTH]
            summary = _remove_emojis(summary)  # 이모지 제거
            category = classify_document_category_fallback(text)
            return summary, category
        except Exception as e:
            raise Exception(f"GPT API 오류: {e}")
    
    def _extractive_summarize(self, text: str, tables: List[str], original_terms: Set[str]) -> str:
        """백업: 추출 요약"""
        sentences = self._split_sentences(text)
        
        if not sentences or len(sentences) <= 3:
            return text[:MAX_SUMMARY_LENGTH]
        
        try:
            vectorizer = TfidfVectorizer(max_features=50, ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform(sentences)
            similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
            scores = np.sum(similarity, axis=1)
            
            weights = np.ones(len(sentences))
            weights[0] = 5.0
            if len(sentences) > 1:
                weights[1] = 3.0
            scores = scores * weights
            
            top_indices = np.argsort(scores)[-5:]
            top_indices = sorted(top_indices)
            
            selected = [sentences[i] for i in top_indices]
            summary = " ".join(selected)
            summary = _fix_corrupted_terms(summary, original_terms)
            
            if len(summary) > MAX_SUMMARY_LENGTH:
                summary = summary[:MAX_SUMMARY_LENGTH] + "..."
            
            if tables:
                table_info = _summarize_table(tables[0])
                if len(tables) > 1:
                    table_info = f"[표] {table_info} 외 {len(tables)-1}개"
                else:
                    table_info = f"[표] {table_info}"
                
                if len(summary) + len(table_info) + 2 <= MAX_SUMMARY_LENGTH:
                    summary = f"{summary} {table_info}"
            
            return summary.strip()
            
        except Exception as e:
            logger.warning(f"추출 요약 실패: {e}")
            return text[:MAX_SUMMARY_LENGTH] + "..."
    
    def _split_sentences(self, text: str) -> List[str]:
        """문장 분리"""
        sents = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sents if s.strip() and len(s.strip()) >= 20]

# ========================
# 전역 인스턴스
# ========================

search_engine = AISearchEngine(client, GMS_MODEL)
_SUMMARIZER = None

def _get_summarizer():
    global _SUMMARIZER
    if _SUMMARIZER is None:
        _SUMMARIZER = GPTSummarizer()
    return _SUMMARIZER

# ========================
# API 엔드포인트
# ========================

@app.get("/")
async def root():
    """헬스 체크"""
    return {
        "service": "DocDoc AI Unified Server",
        "status": "running",
        "model": GMS_MODEL,
        "version": "3.0.0",
        "features": ["search", "summarize"]
    }

@app.get("/health")
async def health_check():
    """상세 헬스 체크"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM nodes WHERE is_folder = false")
        doc_count = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        
        db_status = "healthy"
        db_info = f"{doc_count} documents"
    except Exception as e:
        db_status = "unhealthy"
        db_info = str(e)
    
    return {
        "status": "running",
        "database": db_status,
        "database_info": db_info,
        "ai_model": GMS_MODEL,
        "gms_configured": bool(GMS_API_KEY)
    }

# 검색 엔드포인트
@app.post("/ai_search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    AI 기반 문서 검색
    
    ## 요청
    - **title** (선택): 검색할 제목
    - **content** (필수): 검색할 내용 (최소 5글자)
    - **department_id** (필수): 부서 ID
    - **top_k** (선택): 반환할 결과 수 (기본 10, 최대 50)
    """
    try:
        logger.info(
            f"검색 요청 - title: '{request.title}', "
            f"content: '{request.content[:50]}...', "
            f"department: {request.department_id}, "
            f"top_k: {request.top_k}"
        )
        
        result = search_engine.search_documents(
            query_title=request.title,
            query_content=request.content,
            department_id=request.department_id,
            top_k=request.top_k
        )
        
        return SearchResponse(
            success=True,
            results=[SearchResultItem(**r) for r in result['results']],
            search_time_ms=result['search_time_ms'],
            total_documents_searched=result['total_documents_searched']
        )
        
    except ValueError as e:
        logger.warning(f"검증 오류: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"검색 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="검색 중 오류가 발생했습니다")

@app.get("/api/v1/stats")
async def get_stats():
    """검색 가능한 문서 통계"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        cursor.execute("""
            SELECT COUNT(*) as total_documents
            FROM nodes n
            INNER JOIN original_files of ON n.id = of.node_id
            WHERE n.is_folder = false 
              AND n.deleted_at IS NULL
              AND of.original_text IS NOT NULL
        """)
        stats = cursor.fetchone()
        
        cursor.execute("""
            SELECT 
                d.department_name,
                COUNT(*) as doc_count
            FROM nodes n
            INNER JOIN original_files of ON n.id = of.node_id
            INNER JOIN departments d ON n.departments_id = d.id
            WHERE n.is_folder = false 
              AND n.deleted_at IS NULL
              AND of.original_text IS NOT NULL
            GROUP BY d.department_name
            ORDER BY doc_count DESC
        """)
        by_department = cursor.fetchall()
        
        cursor.close()
        conn.close()
        
        return {
            "total_documents": stats['total_documents'],
            "by_department": [dict(d) for d in by_department],
            "ai_model": GMS_MODEL
        }
        
    except Exception as e:
        logger.error(f"통계 조회 오류: {e}")
        raise HTTPException(status_code=500, detail="통계 조회 중 오류 발생")

# 요약 엔드포인트
@app.post("/summarize_job", summary="문서 요약 + 분류")
async def summarize_job(req: SummarizeJob):
    """
    문서 요약 + 분류 API
    
    - 지원 형식: PDF, DOCX, XLSX, HWP, HWPX, TXT
    - 요약 + 분류 모델: GPT (GMS API)
    - 카테고리: 공문서, 기획서, 보고서, 기타
    - prompt (선택): 커스텀 프롬프트 지정 가능
    """
    local_path = _download_if_needed(req.file_url)
    
    try:
        # 텍스트 및 표 추출
        text, tables = extract_text_from_upload(local_path)
        
        if not text.strip() and not tables:
            raise HTTPException(status_code=400, detail="텍스트 추출 실패")
        
        # GPT 요약 + 분류
        summarizer = _get_summarizer()
        summary, category = summarizer.summarize(text, tables, req.prompt)
        
        # 원본 텍스트
        merged = text
        if tables:
            merged = text + "\n\n[표 내용]\n" + "\n\n".join(tables)
        
        return {
            "original_text": merged.strip(),
            "summary": summary.strip(),
            "category": category
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"처리 실패: {str(e)}")
        
    finally:
        # 임시 파일 삭제
        try:
            if local_path.startswith(tempfile.gettempdir()):
                os.remove(local_path)
        except Exception:
            pass

# ========================
# 서버 실행
# ========================

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("📝 DocDoc AI Unified Server")
    print("="*60)
    print(f"GMS API Key: {'✅ 설정됨' if GMS_API_KEY else '❌ 없음'}")
    print(f"GMS Model: {GMS_MODEL}")
    print(f"GMS Base URL: {GMS_BASE_URL}")
    print(f"포트: 8000")
    print(f"워커 수: 1")
    print("="*60 + "\n")
    
    if not GMS_API_KEY:
        print("[ERROR] .env 파일에 GMS_KEY를 설정해주세요!")
        exit(1)
    
    uvicorn.run(
        "ai_application:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
        log_level="info"
    )