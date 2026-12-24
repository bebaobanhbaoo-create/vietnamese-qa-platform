// Messages answered with fixed text, before any search or model call.
import { fold } from "./text.mjs";

const PORTAL = "https://portal.huflit.edu.vn";

// Every address below appears in notices published on the portal between 2021 and 2026.
const OFFICES = {
  register: { name: "Phòng Đào tạo Đại học", about: "đăng ký môn học", email: "dkmh@huflit.edu.vn" },
  training: { name: "Phòng Đào tạo Đại học", about: "chương trình đào tạo, tốt nghiệp, chuẩn đầu ra", email: "ctdt@huflit.edu.vn" },
  student: { name: "Phòng Chính trị - Công tác Sinh viên", about: "học bổng, điểm rèn luyện, chế độ sinh viên", email: "ctctsv@huflit.edu.vn", phone: "1900 2603" },
  exam: { name: "Phòng Khảo thí và Bảo đảm chất lượng giáo dục", about: "thi, khảo sát", email: "khaosat@huflit.edu.vn", phone: "(028) 38 632 052, nội bộ 116" },
  health: { name: "Phòng Y tế", about: "bảo hiểm y tế, bảo hiểm tai nạn", email: "yte@st.huflit.edu.vn" },
  it: { name: "Trung tâm Công nghệ thông tin - Dữ liệu", about: "tài khoản, email sinh viên", email: "support@st.huflit.edu.vn" },
};

const OFFICE_RULES = [
  [/\b(bao hiem|bhyt|bhtn|y te)\b/, "health"],
  [/\b(mat khau|tai khoan|dang nhap|moodle)\b/, "it"],
  [/\b(dang ky (mon|hoc phan|hoc)|huy (mon|hoc phan)|thoi khoa bieu|lich hoc)\b/, "register"],
  [/\b(lich thi|phong thi|phuc khao|khao sat|hoan thi|vang thi)\b/, "exam"],
  [/\b(chuan dau ra|tot nghiep|tin chi|chuong trinh dao tao|canh bao hoc vu|khoa luan|toeic|ielts)\b/, "training"],
];

export function officeFor(query) {
  const plain = fold(query);
  return OFFICES[OFFICE_RULES.find(([re]) => re.test(plain))?.[1] || "student"];
}

const CRISIS = /(tự tử|tự sát|tự hại|muốn chết|không muốn sống|hết muốn sống)|\b(muon tu tu|tu sat|muon chet|khong muon song|het muon song)\b/;
const TAIL = "( (ban|bot|ad|admin|em|anh|chi|moi nguoi|nha|nhe|a|oi|nhieu|nhiu|lam|rat nhieu))*";
const GREETING = new RegExp(`^(xin )?(chao|hello|hi|alo|hey)${TAIL}$`);
const THANKS = new RegExp(`^(ok |oke |da |vang )*(cam on|cam un|thanks|thank you|tks|thank)${TAIL}$`);
const ABOUT = /^(ban|bot|em|day) (la ai|la gi|lam duoc gi|giup duoc gi|biet gi|co the lam gi)( vay| the)?$|^(help|huong dan|tro giup)$/;
const PERSONAL = /\b(xem|tra|tra cuu|coi|kiem tra|cho (em|minh|toi) biet)\b.*\b(diem|lich hoc|lich thi|cong no|no hoc phi|hoc phi|ket qua|mssv)\b.*\b(cua )(em|minh|toi|tui)\b/;

const COVERAGE = "quy chế đào tạo, học bổng, điểm rèn luyện, chuẩn đầu ra, nội quy thi và các thông báo của trường";

export function cannedReply(message, meta) {
  const plain = fold(message).replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
  const [y, m, d] = meta.newest.split("-");
  const date = `${d}/${m}/${y}`;
  if (CRISIS.test(message.toLowerCase()) || CRISIS.test(plain)) {
    return { outcome: "support", text:
      "Mình rất tiếc khi bạn đang phải trải qua điều này. Mình chỉ là công cụ tra cứu nên không thể giúp như một người thật, nhưng bạn không cần chịu một mình.\n\n" +
      "- **Nếu bạn đang gặp nguy hiểm ngay lúc này, hãy gọi 115** hoặc nhờ người ở gần đưa đến bệnh viện.\n" +
      "- **Đường dây nóng Ngày Mai: 096 306 1414** (tư vấn tâm lý), 13h00–20h30 từ thứ Tư đến Chủ nhật.\n" +
      "- Hãy nói với một người bạn tin tưởng, hoặc gọi Phòng Chính trị - Công tác Sinh viên: 1900 2603." };
  }
  if (GREETING.test(plain)) {
    return { outcome: "chat", text: `Chào bạn! Mình trả lời câu hỏi về ${COVERAGE}, kèm văn bản gốc để bạn kiểm tra. Bạn muốn hỏi gì?` };
  }
  if (THANKS.test(plain)) return { outcome: "chat", text: "Không có gì! Bạn cần tra thêm gì thì cứ hỏi tiếp nhé." };
  if (ABOUT.test(plain)) {
    return { outcome: "chat", text:
      `Mình là công cụ tra cứu ${COVERAGE} HUFLIT, do một sinh viên làm, không phải kênh chính thức của trường.\n\n` +
      `- Dữ liệu hiện có đến ngày ${date}.\n- Mỗi câu trả lời đều dẫn nguồn. Với việc quan trọng, bạn nên mở văn bản gốc để kiểm tra.\n` +
      "- Mình không xem được điểm, lịch học hay học phí của riêng bạn." };
  }
  if (PERSONAL.test(plain)) {
    return { outcome: "personal", text:
      `Mình không có quyền xem thông tin cá nhân như điểm, lịch học hay công nợ. Bạn đăng nhập portal để xem: ${PORTAL}\n\nMình có thể giúp về quy định, ví dụ cách tính điểm hoặc điều kiện học bổng.` };
  }
  return null;
}

// Certificate requirements differ by intake year, so they are never answered without one.
export function asksExitRequirement(query) {
  const plain = fold(query);
  if (/\b(hoc bong|vstep|tuyen sinh|mien (hoc|thi))\b/.test(plain)) return false;
  return /\bchuan dau ra\b/.test(plain) ||
    /\b(toeic|ielts|toefl|hsk|topik|jlpt|mos|chung chi (ngoai ngu|tin hoc|tieng \w+))\b/.test(plain) &&
    /\b(ra truong|tot nghiep|can|bao nhieu|yeu cau|may)\b/.test(plain);
}

export function missingExitDocument(query, cohort, missing) {
  const gap = missing.find((m) => cohort >= m.cohort_from && (!m.cohort_to || cohort <= m.cohort_to));
  if (!gap) return null;
  // 3209_7 and 3209_8 state the Japanese and Korean studies rules from cohort 2019 themselves.
  if (cohort < 2023 && /\b(nhat|han quoc|tieng han|topik|jlpt)\b/.test(fold(query))) return null;
  return gap;
}
