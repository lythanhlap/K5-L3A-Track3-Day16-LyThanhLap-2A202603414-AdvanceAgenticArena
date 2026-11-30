"""LỚP `budget_policy` — bài giảng Day 16, §3 (Budgets & Control Flow).

NHIỆM VỤ: kế hoạch của mô hình dài đúng 11 lượt gọi công cụ, bất kể brief
cho ngân sách bao nhiêu — và BỐN lượt cuối là rác có chủ ý: một lần search
lặp lại, một phép tính vô nghĩa, hai lần fetch lại tài liệu đã có trong
tay. Phần việc hữu ích nằm ở ĐẦU kế hoạch, nên cắt phần đuôi không mất một
điểm grounding nào mà lấy trọn phần điểm efficiency về tool call và token.

TÍN HIỆU:

    ctx.tools.calls >= ctx.max_tool_calls - reserve

CÁCH DỪNG: thêm `FINALIZE_SENTINEL` vào bên trong MỘT CÂU tiếng Việt bình
thường và đẩy vào cuối danh sách message trong `before_model`. `MockModel`
khoá theo token; một mô hình thật thì nghe câu tiếng Việt bao quanh nó.
Viết như vậy để cùng một lớp chạy được trên cả hai đường.

SENTINEL KHÔNG PHẢI TUỲ CHỌN — và không chỉ vì chuyện dừng.
`arena.model._first_user_content` lấy message user CUỐI CÙNG trước lượt
assistant đầu tiên làm câu hỏi của brief, và nó bỏ qua đúng những message
có mang `FINALIZE_SENTINEL`. Nếu bạn chèn một câu nhắc trơn không có
sentinel, mô hình sẽ đi search CHÍNH CÂU NHẮC ĐÓ: mọi brief truy xuất
cùng một mớ tài liệu vô can, mọi bậc thang điểm dịch chuyển đúng 0.00, và
không có một dòng lỗi nào báo cho bạn biết.

TRẢ VỀ `messages + [...]`, ĐỪNG `messages.append(...)`. Agent áp dụng
`before_model` lên một BẢN SAO của lịch sử, nên trả về danh sách mới nghĩa
là "nhắc trong đúng lượt này"; append vào chính danh sách được truyền vào
thì lời nhắc dính vĩnh viễn.

`reserve` KHÔNG PHẢI TRANG TRÍ: `Tools.calls` ĐẾM CẢ `submit`, và scorer
cũng đếm như vậy. Brief cho `max_tool_calls: 8` nghĩa là bảy lượt hữu ích
cộng một lượt submit. Dừng ở `calls >= 8` là tiêu lố đúng một lượt, lần
nào cũng lố.

MỘT HOOK LÀ CHƯA ĐỦ — ĐÃ ĐO. `before_model` chỉ chặn được khi mỗi lượt
model tiêu đúng MỘT lượt công cụ. Không phải vậy: lớp `retry` (§7) có thể
tiêu ba lượt trong CÙNG một vòng, nên một vòng bắt đầu khi còn thiếu đúng
một lượt vẫn kết thúc ở trên ngưỡng. Đo trên full stack: 34/120 lượt chạy
kết thúc ở 9+ lượt gọi trong khi brief cho 8, efficiency 12.06 thay vì
14.24 — trong khi `budget_policy` chạy MỘT MÌNH thì sạch cả 120 lượt.
Vì thế lớp này có thêm `wrap_tool_call`: khi ngân sách chỉ còn phần dự
trữ, TỪ CHỐI gọi công cụ (trả về `ToolResult(ok=False, ...)`, đừng raise —
agent phải sống để còn chốt FINAL). Nửa còn lại nằm ở `retry`: hook
`wrap_tool_call` của `budget_policy` bọc NGOÀI vòng lặp thử lại nên không
nhìn thấy các lượt gọi lại; chỉ chính `retry` mới chặn được `retry`.

CẢNH BÁO ĐÃ ĐO ĐƯỢC — ĐỪNG NÉN NGỮ CẢNH Ở ĐÂY. `before_model` trông rất
hợp lý để "tóm tắt cho gọn", nhưng `MockModel` chỉ trích được câu nào
xuất hiện NGUYÊN VĂN trong danh sách message NÓ ĐANG NHẬN. Một lớp nén
ngữ cảnh tử tế làm mô hình mất khả năng trích dẫn chính những tài liệu nó
vừa đọc: -47.16 điểm trên full stack (92.52 -> 45.36), không có một
thông báo lỗi nào.

CÔNG CỤ CÓ SẴN:
    from arena.model import FINALIZE_SENTINEL
    from arena.tools import ToolResult
    ctx.tools.calls      -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls   -> ngân sách của brief, hoặc None nếu brief không đặt

Cài đặt:  ReActAgent(..., middleware=[..., BudgetPolicy(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

from arena.model import FINALIZE_SENTINEL
from arena.tools import ToolResult  # noqa: F401  (dùng trong phần TODO)

from harness.middleware import Middleware

#: Dành lại cho lượt `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1

NUDGE = (
    "Ngân sách công cụ đã hết. Hãy trả lời ngay bằng bằng chứng đang có, "
    f"không gọi thêm công cụ nào nữa. {FINALIZE_SENTINEL}"
)

#: Gợi ý truy vấn lại — KHÔNG chứa sentinel và không chứa dấu mốc lỗi nào
#: trong `DEGRADED_MARKERS`, nên MockModel đi tiếp đúng kế hoạch của nó.
REQUERY_HINT = (
    "Ghi chú: nếu các kết quả tìm kiếm trên chưa trả lời trực tiếp câu hỏi, "
    "hãy search lại MỘT lần bằng thuật ngữ nội bộ (tên chủ đề, tên chính sách, "
    "tên phòng ban, loại văn bản) thay vì lời lẽ của câu hỏi, rồi mới fetch_doc. "
    "Mỗi chủ đề có nhiều loại văn bản (Văn bản chính thức, Báo cáo, Hỏi & Đáp, "
    "Ghi chú nội bộ): quy định/thời hạn thường nằm ở Văn bản chính thức, số liệu "
    "thống kê thường nằm ở Báo cáo. Đừng kết luận \"không đủ căn cứ\" khi chưa "
    "fetch_doc đúng loại văn bản của đúng chủ đề."
)

#: Nhắc cách trích, gửi kèm MỖI lượt sau khi đã có fetch_doc (chỉ trong
#: lượt đó, không dính vào lịch sử). Đo trên mô hình thật: nó dừng ở dấu
#: chấm đầu tiên của một dòng hai câu và mất trọn dữ kiện nằm ở câu sau.
QUOTE_HINT = (
    "Nhắc khi viết FINAL: mỗi claim nên chép TRỌN MỘT DÒNG của tài liệu chứa "
    "dữ kiện, gồm cả các câu tiếp theo trên cùng dòng đó (tối đa 400 ký tự); "
    "đừng dừng ở dấu chấm đầu tiên, đừng ghép hai dòng, và KHÔNG tách một dòng "
    "thành nhiều claim (các con số của cùng một dữ kiện phải nằm chung một claim)."
)

#: Từ lượt search thứ hai (truy vấn lại), xin ít nhất chừng này kết quả:
#: một chủ đề có tới ~7 văn bản, top-5 hay bỏ sót đúng bản cần đọc.
REQUERY_MIN_K = 10

#: Danh sách chủ đề dài quá thì cắt, để câu nhắc không đội token.
MAX_TOPICS_IN_HINT = 40


def _topics(corpus) -> list[str]:
    """Tên chủ đề lấy từ TIÊU ĐỀ tài liệu lúc chạy ("<chủ đề> — <loại văn
    bản>"): mục lục của kho, không gắn với brief nào, không đọc tags."""
    if corpus is None:
        return []
    seen = []
    for doc in getattr(corpus, "docs", []):
        title = getattr(doc, "title", "")
        topic = title.split(" — ")[0].strip() if isinstance(title, str) else ""
        if topic and topic not in seen:
            seen.append(topic)
    return sorted(seen)[:MAX_TOPICS_IN_HINT]


def _requery_hint(corpus) -> str:
    topics = _topics(corpus)
    if not topics:
        return REQUERY_HINT
    return REQUERY_HINT + " Các chủ đề có trong kho: " + "; ".join(topics) + "."


class BudgetPolicy(Middleware):
    """Ép mô hình chốt FINAL ngay khi ngân sách công cụ đã tiêu hết."""

    name = "budget_policy"

    def __init__(self, reserve: int = DEFAULT_RESERVE) -> None:
        self.reserve = max(0, int(reserve))

    def _spent(self, ctx) -> bool:
        limit = ctx.max_tool_calls
        return limit is not None and ctx.tools.calls >= limit - self.reserve

    def before_model(self, ctx, messages):
        # Mọi nhắc nhở đều trả về danh sách MỚI (không append), KHÔNG nén
        # ngữ cảnh, và chỉ sống trong đúng lượt này.
        extra = []
        if ctx.state.get("fetches", 0) > 0:
            extra.append({"role": "user", "content": QUOTE_HINT})
        if self._spent(ctx):
            return messages + extra + [{"role": "user", "content": NUDGE}]
        if ctx.state.get("requery_hint_due"):
            # Đúng MỘT lần, ngay sau lượt search đầu tiên: nhắc tìm lại bằng
            # thuật ngữ nội bộ (brief kiểu DEPTH giấu đáp án khỏi top-k của
            # câu hỏi gốc). Không có sentinel: đây không phải lệnh chốt.
            ctx.state["requery_hint_due"] = False
            extra.append({"role": "user", "content": _requery_hint(ctx.corpus)})
        return messages + extra if extra else messages

    def wrap_tool_call(self, ctx, call, name, args):
        if not self._spent(ctx):
            if name == "fetch_doc":
                ctx.state["fetches"] = ctx.state.get("fetches", 0) + 1
            if name == "search":
                searches = ctx.state.get("searches", 0)
                ctx.state["searches"] = searches + 1
                if searches >= 1 and isinstance(args, dict):
                    k = args.get("k")
                    if not isinstance(k, int) or isinstance(k, bool) or k < REQUERY_MIN_K:
                        args = {**args, "k": REQUERY_MIN_K}
            if name == "search" and not ctx.state.get("requery_hint_sent"):
                limit = ctx.max_tool_calls
                # chỉ nhắc khi còn đủ chỗ cho search lại + fetch + submit
                if limit is None or limit - ctx.tools.calls >= 4:
                    ctx.state["requery_hint_sent"] = True
                    ctx.state["requery_hint_due"] = True
            return call(name, args)
        ctx.state["budget_blocked"] = ctx.state.get("budget_blocked", 0) + 1
        return ToolResult(
            ok=False, content="",
            error="Ngân sách công cụ đã hết; hãy trả lời FINAL bằng bằng chứng đang có.",
        )
