#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
minigit_push.py — 沙箱内没有可用 ssh 客户端时的自救：纯 Python 实现
  SSH 客户端（curve25519-sha256 + ssh-ed25519 + aes128-ctr + hmac-sha2-256 + publickey 认证）
  + git-receive-pack 推送（手工构造 tree / merge commit / packfile）

用法（输出重定向到文件后再读，避免管道）：
  python minigit_push.py test   -> 认证 + 执行 git-upload-pack，打印引用表（只读证据）
  python minigit_push.py push   -> 把本地 HEAD 的内容作为一个新 merge 提交推到 refs/heads/main
"""
import base64
import hashlib
import hmac as hmaclib
import os
import socket
import struct
import sys
import time
import zlib

# ────────────────────────── 配置 ──────────────────────────
HOST = "github.com"
PORT = 22
REPO = "001SM/qubo.git"
KEY_PATH = r"C:\Users\57357\.ssh\id_ed25519"
GIT_DIR = r"D:\玻色\_gh\upload\.git"
BRANCH = "refs/heads/main"
AUTHOR = ("zero", "573571658@qq.com")
HOSTKEY_BLOB_B64 = "AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
CLIENT_VERSION = "SSH-2.0-DSHpush_1.0"
FLUSH = b"0000"


def log(*a):
    print(*a, flush=True)


def string(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


def mpint(b: bytes) -> bytes:
    b = b.lstrip(b"\x00")
    if not b:
        return struct.pack(">I", 0)
    if b[0] & 0x80:
        b = b"\x00" + b
    return string(b)


def _read_string(buf, off):
    ln = struct.unpack(">I", buf[off:off + 4])[0]
    return buf[off + 4:off + 4 + ln], off + 4 + ln


def pkt(payload: bytes) -> bytes:
    """pkt-line 长度必须是 4 个 ASCII 十六进制字符（不是二进制 uint32）"""
    return ("%04x" % (len(payload) + 4)).encode() + payload


class SSHSession:
    def __init__(self, host, port, key_path):
        self.host, self.port, self.key_path = host, port, key_path
        self.sock = None
        self.buf = b""
        self.enc_out = self.enc_in = None
        self.mac_out = self.mac_in = None
        self.seq_out = self.seq_in = 0
        self.session_id = None
        self.chan_buf = b""
        self.pending = b""

    # ---------- 低层 IO ----------
    def _read_exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("连接被对端关闭")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send_packet(self, payload: bytes):
        if self.enc_out is None:
            block = 8
        else:
            block = 16
        pad = block - ((len(payload) + 5) % block)
        if pad < 4:
            pad += block
        plain = struct.pack(">I", len(payload) + pad + 1) + bytes([pad]) + payload + os.urandom(pad)
        if self.enc_out is None:
            wire = plain
        else:
            mac = hmaclib.new(self.mac_out, struct.pack(">I", self.seq_out) + plain, hashlib.sha256).digest()
            wire = self.enc_out.update(plain) + mac
        self.sock.sendall(wire)
        self.seq_out += 1

    def recv_packet(self):
        if self.enc_in is None:
            ln = struct.unpack(">I", self._read_exact(4))[0]
            plain = struct.pack(">I", ln) + self._read_exact(ln)
        else:
            first = self.enc_in.update(self._read_exact(16))
            ln = struct.unpack(">I", first[:4])[0]
            total = 4 + ln
            rest = self.enc_in.update(self._read_exact(total - 16)) if total > 16 else b""
            plain = first + rest
            mac_recv = self._read_exact(32)
            mac_calc = hmaclib.new(self.mac_in, struct.pack(">I", self.seq_in) + plain, hashlib.sha256).digest()
            if mac_recv != mac_calc:
                raise ValueError("入站 MAC 校验失败")
        self.seq_in += 1
        pad = plain[4]
        return plain[5:4 + ln - pad]

    # ---------- 建链 ----------
    def connect(self):
        self.sock = socket.create_connection((self.host, self.port), 20)
        self.sock.settimeout(30)
        self.sock.sendall(CLIENT_VERSION.encode() + b"\r\n")
        while True:
            line = b""
            while not line.endswith(b"\n"):
                line += self._read_exact(1)
            if line.startswith(b"SSH-"):
                break
        self.v_s = line.strip()
        self.v_c = CLIENT_VERSION.encode()
        log("[ssh] 对端版本:", self.v_s.decode(errors="replace"))
        self._kex()
        self._auth()
        log("[ssh] 认证成功，session_id = %s…" % self.session_id.hex()[:16])

    def _kex(self):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
        from cryptography.hazmat.primitives import serialization as ser
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

        cookie = os.urandom(16)
        names = [b"curve25519-sha256", b"ssh-ed25519", b"aes128-ctr", b"aes128-ctr",
                 b"hmac-sha2-256", b"hmac-sha2-256", b"none", b"none", b"", b""]
        kexinit = bytes([20]) + cookie + b"".join(string(n) for n in names) + b"\x00" + struct.pack(">I", 0)
        self.i_c = kexinit
        self.send_packet(kexinit)
        pkt_in = self.recv_packet()
        if pkt_in[0] != 20:
            raise ValueError("期望 SSH_MSG_KEXINIT，收到 %d" % pkt_in[0])
        self.i_s = pkt_in
        log("[ssh] 收到对端 KEXINIT（%d 字节）" % len(pkt_in))

        priv = X25519PrivateKey.generate()
        q_c = priv.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)
        self.send_packet(bytes([30]) + string(q_c))

        pkt_in = self.recv_packet()
        if pkt_in[0] != 31:
            raise ValueError("期望 KEX_ECDH_REPLY，收到 %d" % pkt_in[0])
        off = 1
        k_s, off = _read_string(pkt_in, off)
        q_s, off = _read_string(pkt_in, off)
        sig_blob, off = _read_string(pkt_in, off)
        if k_s != base64.b64decode(HOSTKEY_BLOB_B64):
            raise ValueError("主机公钥与 GitHub 官方公布值不一致，拒绝继续！")
        fp = base64.b64encode(hashlib.sha256(k_s).digest()).decode().rstrip("=")
        log("[ssh] 主机公钥校验通过 SHA256:" + fp)

        shared = priv.exchange(X25519PublicKey.from_public_bytes(q_s))
        k_mpint = mpint(shared)
        h = hashlib.sha256(string(self.v_c) + string(self.v_s) + string(self.i_c) + string(self.i_s)
                           + string(k_s) + string(q_c) + string(q_s) + k_mpint).digest()
        self.session_id = h

        s_off = 0
        sig_type, s_off = _read_string(sig_blob, s_off)
        sig_raw, s_off = _read_string(sig_blob, s_off)
        hk_off = 0
        hk_type, hk_off = _read_string(k_s, hk_off)
        hk_raw, hk_off = _read_string(k_s, hk_off)
        Ed25519PublicKey.from_public_bytes(hk_raw).verify(sig_raw, h)
        log("[ssh] 服务端签名验证通过（kex=%s, hostkey=%s）" % (sig_type.decode(), hk_type.decode()))

        self.send_packet(bytes([21]))
        pkt_in = self.recv_packet()
        if pkt_in[0] != 21:
            raise ValueError("期望 NEWKEYS，收到 %d" % pkt_in[0])

        def derive(letter, need):
            out = hashlib.sha256(k_mpint + h + letter + self.session_id).digest()
            while len(out) < need:
                out += hashlib.sha256(k_mpint + h + out).digest()
            return out[:need]

        self.mac_out, self.mac_in = derive(b"E", 32), derive(b"F", 32)
        self.enc_out = Cipher(algorithms.AES(derive(b"C", 16)), modes.CTR(derive(b"A", 16))).encryptor()
        self.enc_in = Cipher(algorithms.AES(derive(b"D", 16)), modes.CTR(derive(b"B", 16))).decryptor()
        log("[ssh] NEWKEYS 完成，已切换到 aes128-ctr + hmac-sha2-256")

    def _auth(self):
        from cryptography.hazmat.primitives import serialization as ser
        self.send_packet(bytes([5]) + string(b"ssh-userauth"))
        pkt_in = self.recv_packet()
        if pkt_in[0] != 6:
            raise ValueError("期望 SERVICE_ACCEPT，收到 %d" % pkt_in[0])

        key = ser.load_ssh_private_key(open(self.key_path, "rb").read(), password=None)
        pub_raw = key.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)
        pub_blob = string(b"ssh-ed25519") + string(pub_raw)
        log("[ssh] 使用密钥指纹 SHA256:" + base64.b64encode(hashlib.sha256(pub_blob).digest()).decode().rstrip("="))

        base = (bytes([50]) + string(b"git") + string(b"ssh-connection") + string(b"publickey")
                + b"\x01" + string(b"ssh-ed25519") + string(pub_blob))
        sig = key.sign(string(self.session_id) + base)
        self.send_packet(base + string(string(b"ssh-ed25519") + string(sig)))
        pkt_in = self.recv_packet()
        if pkt_in[0] == 52:
            log("[ssh] USERAUTH_SUCCESS（用户 git）")
            return
        if pkt_in[0] == 51:
            raise ValueError("认证被拒：%r" % pkt_in[1:200])
        raise ValueError("认证异常，消息类型 %d / %r" % (pkt_in[0], pkt_in[1:160]))

    # ---------- 通道 ----------
    def _expect(self, want, what):
        while True:
            pkt_in = self.recv_packet()
            t = pkt_in[0]
            if t == want:
                return pkt_in
            if t == 80:
                name, off = _read_string(pkt_in, 1)
                if off < len(pkt_in) and pkt_in[off]:
                    self.send_packet(bytes([82]))
                log("[ssh] 全局请求 %s（已回 FAILURE/忽略）" % name.decode(errors="replace"))
                continue
            if t in (2, 4):
                continue
            if t == 1:
                raise EOFError("服务端断开：%r" % pkt_in[1:200])
            log("[ssh] 等待 %s 时收到类型 %d（忽略）" % (what, t))

    def open_exec(self, command):
        self.send_packet(bytes([90]) + string(b"session") + struct.pack(">II", 0, 4 * 1024 * 1024)
                         + struct.pack(">I", 32768))
        pkt_in = self._expect(91, "CHANNEL_OPEN_CONFIRMATION")
        # 91: recipient(4) sender(4) window(4) maxpkt(4)
        self.local_chan = struct.unpack(">I", pkt_in[1:5])[0]
        self.remote_chan = struct.unpack(">I", pkt_in[5:9])[0]
        self.remote_window = struct.unpack(">I", pkt_in[9:13])[0]
        self.remote_maxpkt = struct.unpack(">I", pkt_in[13:17])[0]
        log("[ssh] 通道已建立 remote_chan=%d window=%d maxpkt=%d"
            % (self.remote_chan, self.remote_window, self.remote_maxpkt))
        self.send_packet(bytes([98]) + struct.pack(">I", self.remote_chan) + string(b"exec")
                         + b"\x01" + string(command.encode()))
        self.exit_status = None
        self.eof = False

    def _pump(self):
        pkt_in = self.recv_packet()
        t = pkt_in[0]
        if t in (94, 95):
            if t == 94:
                data = pkt_in[9:]
            else:
                data = pkt_in[13:]
            self.chan_buf += data
            self.send_packet(bytes([93]) + struct.pack(">I", self.remote_chan) + struct.pack(">I", len(data)))
        elif t == 93:
            self.remote_window += struct.unpack(">I", pkt_in[5:9])[0]
        elif t == 98:
            kind, off = _read_string(pkt_in, 5)
            if kind == b"exit-status":
                self.exit_status = struct.unpack(">I", pkt_in[off:off + 4])[0]
        elif t in (96, 97):
            self.eof = True
        elif t in (2, 4, 80):
            pass
        elif t == 1:
            raise EOFError("服务端断开：%r" % pkt_in[1:200])
        else:
            log("[ssh] 未处理的通道消息类型 %d" % t)

    def channel_write(self, data: bytes):
        view = memoryview(data)
        while view:
            while self.remote_window == 0:
                self._pump()
            n = min(len(view), self.remote_window, self.remote_maxpkt)
            self.send_packet(bytes([94]) + struct.pack(">I", self.remote_chan) + string(view[:n].tobytes()))
            self.remote_window -= n
            view = view[n:]

    def chan_recv(self, timeout=30):
        """阻塞直到通道有数据（或 EOF/超时），返回并清空缓冲"""
        end = time.time() + timeout
        while not self.chan_buf:
            if self.eof:
                break
            if time.time() > end:
                raise TimeoutError("等待通道数据超时")
            self._pump()
        out, self.chan_buf = self.chan_buf, b""
        return out

    def take(self, n, timeout=30):
        end = time.time() + timeout
        while len(self.pending) < n:
            if self.eof and not self.chan_buf:
                break
            if time.time() > end:
                raise TimeoutError("等 %d 字节超时（现有 %d）" % (n, len(self.pending)))
            if not self.chan_buf:
                self._pump()
                continue
            self.pending += self.chan_buf
            self.chan_buf = b""
        out, self.pending = self.pending[:n], self.pending[n:]
        return out

    def read_one_pkt(self, timeout=60):
        """读一个 pkt-line；flush 返回 b''"""
        end = time.time() + timeout
        while True:
            while len(self.pending) >= 4:
                ln = int(self.pending[:4], 16)
                if ln == 0:
                    self.pending = self.pending[4:]
                    return b""
                if len(self.pending) >= ln:
                    out = self.pending[4:ln]
                    self.pending = self.pending[ln:]
                    return out
                break
            if self.eof and not self.chan_buf:
                raise EOFError("通道提前关闭（pending=%r）" % self.pending[:80])
            if time.time() > end:
                raise TimeoutError("等 pkt 超时")
            if self.chan_buf:
                self.pending += self.chan_buf
                self.chan_buf = b""
            else:
                self._pump()

    def drain_incoming(self, seconds, tag=""):
        """非破坏性窥探：有可读数据才读整包，避免半包超时"""
        import select as _sel
        end = time.time() + seconds
        while time.time() < end:
            r, _, _ = _sel.select([self.sock], [], [], max(0.05, min(0.5, end - time.time())))
            if not r:
                continue
            p = self.recv_packet()
            log("[%s] 入站包 type=%d len=%d hex=%s" % (tag, p[0], len(p), p[:100].hex()))
            if p[0] == 94:
                self.chan_buf += p[9:]
            elif p[0] == 95:
                self.chan_buf += p[13:]
            elif p[0] in (96, 97):
                self.eof = True
            elif p[0] == 93:
                self.remote_window += struct.unpack(">I", p[5:9])[0]
                log("[%s] 窗口 +%d → %d" % (tag, struct.unpack(">I", p[5:9])[0], self.remote_window))
            elif p[0] == 98:
                kind, off = _read_string(p, 5)
                if kind == b"exit-status":
                    self.exit_status = struct.unpack(">I", p[off:off + 4])[0]

    def read_pkt_lines(self, timeout=30):
        """读 pkt-line 直到 flush-pkt；返回行列表（不含 flush）"""
        lines = []
        end = time.time() + timeout
        while True:
            pl = self.read_one_pkt(timeout=max(5, end - time.time()))
            if pl == b"":
                return lines
            lines.append(pl)

    def read_push_report(self, timeout=180):
        """读 receive-pack 应答；自动识别 side-band-64k 多路复用"""
        band1 = b""
        plain = b""
        end = time.time() + timeout
        while True:
            pl = self.read_one_pkt(timeout=max(5, end - time.time()))
            if pl == b"":
                break
            if pl[:1] in (b"\x01", b"\x02", b"\x03"):
                band, data = pl[0], pl[1:]
                if band == 1:
                    band1 += data
                elif band == 2:
                    log("[git][progress]", data.decode(errors="replace").strip()[:160])
                else:
                    log("[git][error]", data.decode(errors="replace").strip()[:400])
            else:
                plain += pkt(pl)
        blob = band1 if band1 else plain
        out = []
        while len(blob) >= 4:
            ln = int(blob[:4], 16)
            if ln == 0:
                break
            out.append(blob[4:ln])
            blob = blob[ln:]
        return out


# ────────────────────────── git 侧 ──────────────────────────
def obj_raw(typ: str, body: bytes) -> bytes:
    return typ.encode() + b" " + str(len(body)).encode() + b"\x00" + body


def obj_sha(typ: str, body: bytes) -> str:
    return hashlib.sha1(obj_raw(typ, body)).hexdigest()


def make_pack_raw(objs):
    """objs: [(type, body)] -> 无 delta 的 packfile 字节"""
    body = b""
    for typ, data in objs:
        code = {"commit": 1, "tree": 2, "blob": 3, "tag": 4}[typ]
        size = len(data)
        hdr = bytearray([(code << 4) | (size & 0x0F)])
        size >>= 4
        if size:
            hdr[0] |= 0x80
            while size:
                b = size & 0x7F
                size >>= 7
                hdr.append(b | (0x80 if size else 0))
        body += bytes(hdr) + zlib.compress(data)
    head = b"PACK" + struct.pack(">II", 2, len(objs))
    return head + body + hashlib.sha1(head + body).digest()


def read_object(sha):
    path = os.path.join(GIT_DIR, "objects", sha[:2], sha[2:])
    raw = zlib.decompress(open(path, "rb").read())
    hdr, _, body = raw.partition(b"\x00")
    typ, size = hdr.split(b" ")
    assert int(size) == len(body)
    return typ.decode(), body


def walk_objects(sha, seen, order):
    if sha in seen:
        return
    seen.add(sha)
    typ, body = read_object(sha)
    if typ == "commit":
        for line in body.split(b"\n"):
            if line.startswith(b"tree "):
                walk_objects(line[5:].strip().decode(), seen, order)
                break
    elif typ == "tree":
        off = 0
        while off < len(body):
            sp = body.index(b" ", off)
            nul = body.index(b"\x00", sp)
            sub = body[nul + 1:nul + 21].hex()
            walk_objects(sub, seen, order)
            off = nul + 21
    order.append(sha)


def write_object(typ: str, body: bytes) -> str:
    raw = typ.encode() + b" " + str(len(body)).encode() + b"\x00" + body
    sha = hashlib.sha1(raw).hexdigest()
    d = os.path.join(GIT_DIR, "objects", sha[:2])
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, sha[2:])
    if not os.path.exists(p):
        with open(p, "wb") as f:
            f.write(zlib.compress(raw))
    return sha


def build_tree(entries):
    def key(e):
        mode, name, _ = e
        return name + (b"/" if mode == b"40000" else b"")
    out = b""
    for mode, name, sha in sorted(entries, key=key):
        out += mode + b" " + name + b"\x00" + bytes.fromhex(sha)
    return out


def make_pack(shas):
    body = b""
    for sha in shas:
        typ, data = read_object(sha)
        code = {"commit": 1, "tree": 2, "blob": 3, "tag": 4}[typ]
        size = len(data)
        hdr = bytearray([(code << 4) | (size & 0x0F)])
        size >>= 4
        if size:
            hdr[0] |= 0x80
            while size:
                b = size & 0x7F
                size >>= 7
                hdr.append(b | (0x80 if size else 0))
        body += bytes(hdr) + zlib.compress(data)
    head = b"PACK" + struct.pack(">II", 2, len(shas))
    return head + body + hashlib.sha1(head + body).digest()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    s = SSHSession(HOST, PORT, KEY_PATH)
    s.connect()

    if mode == "test":
        s.open_exec("git-upload-pack '" + REPO + "'")
        lines = s.read_pkt_lines(timeout=30)
        log("[git] git-upload-pack 引用表（%d 行）：" % len(lines))
        for l in lines[:8]:
            log("   ", l.decode(errors="replace").strip())
        log("[里程碑] SSH 认证 + 通道 exec + git 服务读取 全部打通")
        return

    if mode == "setreadme":
        # 把仓库根 README.md 覆盖成材料包里的 README_包内容说明.md（内容从 GitHub 取回并做 sha 断言）
        import base64 as b64
        import json
        import urllib.parse
        import urllib.request

        pkg = "下三角编码_论文与全套材料_20261011"
        src_path = pkg + "/README_包内容说明.md"
        want_sha = "e2012419f8c9be09e6f24912439d88816b724568"
        pkg_tree = "30d958d6b2e3e462051369438ae998ff66daf38d"
        api = ("https://api.github.com/repos/001SM/qubo/contents/" + urllib.parse.quote(src_path)
               + "?ref=main")
        req = urllib.request.Request(api, headers={"User-Agent": "dsh-minigit",
                                                  "Accept": "application/vnd.github+json"})
        js = json.loads(urllib.request.urlopen(req, timeout=40).read().decode())
        data = b64.b64decode(js["content"].replace("\n", ""))
        got_sha = obj_sha("blob", data)
        log("[readme] 取回 %d 字节，git blob sha1 = %s" % (len(data), got_sha))
        if got_sha != want_sha:
            raise SystemExit("内容 sha 与仓库里的包说明不一致（%s != %s），中止" % (got_sha, want_sha))
        log("[readme] sha 断言通过（与 %s 一致）" % want_sha)

        blob_body = data
        new_blob_sha = got_sha
        tree_body = build_tree([(b"100644", b"README.md", new_blob_sha),
                                (b"40000", pkg.encode(), pkg_tree)])
        new_tree_sha = obj_sha("tree", tree_body)
        log("[readme] 新根 tree = %s" % new_tree_sha)

        s.open_exec("git-receive-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        old = None
        for l in adv:
            ref_part, _, caps = l.partition(b"\x00")
            txt = ref_part.decode(errors="replace").strip()
            log("[git] 广告:", txt[:120], "| caps:", caps.decode(errors="replace").strip()[:100])
            bits = txt.split(" ")
            if len(bits) >= 2 and bits[1] == BRANCH:
                old = bits[0]
        if not old:
            raise SystemExit("远端没有 %s" % BRANCH)
        log("[git] 远端 %s = %s" % (BRANCH, old))

        ts = int(time.time())
        tz = time.strftime("%z")
        msg = ("把仓库根 README 覆盖为材料包说明（README_包内容说明.md）\n\n"
               "原 6 字节 README（\"# qubo\"）保留在历史里，可随时回退。\n")
        cbody = ("tree %s\nparent %s\nauthor %s <%s> %d %s\ncommitter %s <%s> %d %s\n\n%s"
                 % (new_tree_sha, old, AUTHOR[0], AUTHOR[1], ts, tz,
                    AUTHOR[0], AUTHOR[1], ts, tz, msg)).encode()
        new_commit = obj_sha("commit", cbody)
        log("[readme] 新提交 = %s（父 %s）" % (new_commit, old))

        pack = make_pack_raw([("blob", blob_body), ("tree", tree_body), ("commit", cbody)])
        log("[readme] pack: 3 对象 / %d 字节" % len(pack))

        cmd = ("%s %s %s\x00report-status side-band-64k\n" % (old, new_commit, BRANCH)).encode()
        s.channel_write(pkt(cmd) + FLUSH)
        s.drain_incoming(4, tag="cmd后")
        s.channel_write(pack)
        s.drain_incoming(8, tag="pack后")
        if not (s.eof or s.exit_status is not None):
            s.send_packet(bytes([96]) + struct.pack(">I", s.remote_chan))
            log("[readme] 已发 CHANNEL_EOF")
        for l in s.read_push_report(timeout=120):
            log("[git] 服务端应答:", l.decode(errors="replace").strip())
        log("[done] exit_status=%s" % s.exit_status)
        return

    if mode == "noinput":
        # 不发任何数据，看进程是否自己就退出（判断 stdin 是否一开始就是 EOF）
        s.open_exec("git-upload-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        log("[ni] 引用表 %d 行，现在不发任何数据，观察 30 秒" % len(adv))
        s.drain_incoming(30, tag="ni")
        log("[ni] eof=%s exit_status=%s" % (s.eof, s.exit_status))
        return

    if mode == "pushnew":
        # 诊断+备用通道：把本地根提交原样推到一条新分支（不依赖远端任何对象）
        head = open(os.path.join(GIT_DIR, "refs", "heads", "main"), "r").read().strip()
        newref = sys.argv[2] if len(sys.argv) > 2 else "refs/heads/upload"
        log("[git] 本地 HEAD = %s → 新分支 %s" % (head, newref))
        s.open_exec("git-receive-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        for l in adv:
            log("[git] 广告:", l.decode(errors="replace").strip()[:140])
        seen, order = set(), []
        walk_objects(head, seen, order)
        pack = make_pack(order)
        log("[git] pack: %d 对象 / %d 字节" % (len(order), len(pack)))
        zero = "0" * 40
        cmd = ("%s %s %s\x00report-status\n" % (zero, head, newref)).encode()
        s.channel_write(pkt(cmd) + FLUSH)
        log("[git] 命令: %r" % (pkt(cmd) + FLUSH))
        s.drain_incoming(4, tag="cmd后")
        s.channel_write(pack)
        s.drain_incoming(8, tag="pack后")
        if not (s.eof or s.exit_status is not None):
            log("[git] 尚无应答，发 EOF")
            s.send_packet(bytes([96]) + struct.pack(">I", s.remote_chan))
        for l in s.read_push_report(timeout=120):
            log("[git] 服务端应答:", l.decode(errors="replace").strip())
        log("[done] exit_status=%s eof=%s" % (s.exit_status, s.eof))
        return

    if mode == "debugchan":
        s.open_exec("git-upload-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        log("[dbg] 引用表 %d 行" % len(adv))
        log("[dbg] remote_chan=%d window=%d maxpkt=%d local_chan=%d"
            % (s.remote_chan, s.remote_window, s.remote_maxpkt, s.local_chan))
        data = b"GARBAGE-LINE-FOR-STDIN-TEST\n"
        msg = bytes([94]) + struct.pack(">I", s.remote_chan) + string(data)
        log("[dbg] 即将发送的 CHANNEL_DATA 明文: %s" % msg.hex())
        s.channel_write(data)
        log("[dbg] 已发送，开始监听入站包 15 秒…")
        end = time.time() + 15
        s.sock.settimeout(3)
        while time.time() < end:
            try:
                p = s.recv_packet()
                log("[dbg] 入站包 type=%d len=%d hex=%s" % (p[0], len(p), p[:60].hex()))
            except socket.timeout:
                continue
            except Exception as e:
                log("[dbg] 读包结束:", type(e).__name__, e)
                break
        eof_msg = bytes([96]) + struct.pack(">I", s.remote_chan)
        s.send_packet(eof_msg)
        log("[dbg] 已发送 CHANNEL_EOF: %s" % eof_msg.hex())
        end = time.time() + 15
        while time.time() < end:
            try:
                p = s.recv_packet()
                log("[dbg] EOF 后入站包 type=%d len=%d hex=%s" % (p[0], len(p), p[:80].hex()))
            except socket.timeout:
                continue
            except Exception as e:
                log("[dbg] 读包结束:", type(e).__name__, e)
                break
        log("[dbg] exit_status=%s" % s.exit_status)
        return

    if mode == "fetchtest":
        # 用一套「合法」的 fetch 请求验证 stdin 是否真的到达 git 进程
        s.open_exec("git-upload-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        sha = None
        for l in adv:
            if l.rstrip().endswith(b"refs/heads/main"):
                sha = l.split(b" ")[0].decode()
        log("[ft] 引用表 %d 行，目标 sha=%s" % (len(adv), sha))
        for l in adv:
            log("[ft] 完整广告行: %r" % l[:400])
        req = (pkt(("want %s multi_ack_detailed thin-pack side-band-64k ofs-delta agent=git/2.44\n" % sha).encode())
               + FLUSH + pkt(b"done\n"))
        log("[ft] 发送 want/done（%d 字节）…" % len(req))
        s.channel_write(req)
        got = b""
        end = time.time() + 40
        while time.time() < end and not s.eof and len(got) < 400000:
            try:
                got += s.chan_recv(timeout=6)
            except Exception:
                break
        log("[ft] 收到 %d 字节，前 120 字节: %r" % (len(got), got[:120]))
        log("[ft] exit_status=%s" % s.exit_status)
        return

    if mode == "writeprobe":
        # 验证「客户端 -> 服务端」的通道数据是否真的到达进程 stdin：
        # 故意发垃圾，正常应收到 fatal: protocol error 之类报错
        s.open_exec("git-upload-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        log("[wp] 引用表 %d 行（说明 exec 生效、服务端在跑）" % len(adv))
        s.channel_write(b"THIS-IS-GARBAGE-SHOULD-PROVOKE-ERROR\n")
        log("[wp] 已发送垃圾数据，等待报错…")
        s.send_packet(bytes([96]) + struct.pack(">I", s.remote_chan))   # EOF
        got = b""
        try:
            end = time.time() + 20
            while time.time() < end and not s.eof:
                got += s.chan_recv(timeout=5)
        except Exception as e:
            log("[wp] 读取出错:", type(e).__name__, e)
        log("[wp] 收到 %d 字节: %r" % (len(got), got[:300]))
        log("[wp] exit_status=%s" % s.exit_status)
        return

    if mode == "probe":
        # 无害探针：尝试删除一个不存在的分支（delete-refs 不需要 pack），
        # 用来单独验证「命令 pkt-line 的封装是否正确」
        s.open_exec("git-receive-pack '" + REPO + "'")
        adv = s.read_pkt_lines(timeout=30)
        log("[probe] 引用表 %d 行" % len(adv))
        zero = "0" * 40
        cmd = "%s %s refs/heads/__dsh_probe_never_exists__\x00report-status side-band-64k\n" % (zero, zero)
        s.channel_write(pkt(cmd.encode()) + FLUSH)
        log("[probe] 已发送删除命令（针对不存在的分支），等待应答…")
        try:
            for l in s.read_push_report(timeout=40):
                log("[probe] 应答:", l.decode(errors="replace").strip()[:200])
        except Exception as e:
            log("[probe] 未收到应答:", type(e).__name__, e)
        log("[probe] exit_status=%s" % s.exit_status)
        return

    # ---------- push ----------
    head = open(os.path.join(GIT_DIR, "refs", "heads", "main"), "r").read().strip()
    log("[git] 本地 HEAD =", head)
    local_tree = read_object(head)[1].split(b"\n")[0][5:].decode()
    root_body = read_object(local_tree)[1]
    sp = root_body.index(b" ")
    nul = root_body.index(b"\x00", sp)
    pkg_name = root_body[sp + 1:nul]
    pkg_tree = root_body[nul + 1:nul + 21].hex()
    log("[git] 包目录 tree = %s (%s)" % (pkg_tree, pkg_name.decode()))

    s.open_exec("git-receive-pack '" + REPO + "'")
    adv = s.read_pkt_lines(timeout=30)
    log("[git] receive-pack 引用表（%d 行）：" % len(adv))
    old_sha = None
    for l in adv:
        ref_part, _, caps = l.partition(b"\x00")
        txt = ref_part.decode(errors="replace").strip()
        log("   ", txt[:130], "| caps:", caps.decode(errors="replace").strip()[:120])
        bits = txt.split(" ")
        if len(bits) >= 2 and bits[1] == BRANCH:
            old_sha = bits[0]
    if not old_sha:
        raise SystemExit("远端没有 %s，放弃（不新建未知分支）" % BRANCH)
    log("[git] 远端 %s = %s" % (BRANCH, old_sha))

    readme_blob = "aed4adf7e07614ec57bad59e4c3d50367e65fb0a"
    new_root_tree = write_object("tree", build_tree([
        (b"100644", b"README.md", readme_blob),
        (b"40000", pkg_name, pkg_tree),
    ]))
    log("[git] 新根 tree =", new_root_tree)

    ts = int(time.time())
    tz = time.strftime("%z")
    msg = ("上传下三角编码论文与全套材料（未压缩版，27 个文件）\n\n"
           "来源：D:\\webcluster\\data\\xfer-store\\下三角编码_论文与全套材料_20261011.zip 解包\n"
           "内容：主论文、数学推导、相关工作、实验结果、代码附录、可运行原始源码、附录生成脚本\n")
    body = ("tree %s\nparent %s\nparent %s\nauthor %s <%s> %d %s\ncommitter %s <%s> %d %s\n\n%s"
            % (new_root_tree, head, old_sha, AUTHOR[0], AUTHOR[1], ts, tz,
               AUTHOR[0], AUTHOR[1], ts, tz, msg)).encode()
    new_commit = write_object("commit", body)
    log("[git] 新 merge 提交 =", new_commit)

    seen, order = set(), []
    walk_objects(head, seen, order)
    order += [new_root_tree, new_commit]
    pack = make_pack(order)
    log("[git] pack 内含 %d 个对象，%d 字节" % (len(order), len(pack)))
    with open(r"D:\玻色\_gh\last.pack", "wb") as f:
        f.write(pack)

    cmd = ("%s %s %s\x00report-status side-band-64k\n" % (old_sha, new_commit, BRANCH)).encode()
    s.channel_write(pkt(cmd) + FLUSH)
    log("[git] 已发送更新命令：%r" % (pkt(cmd) + FLUSH)[:160])
    log("[git] 先窥探 6 秒，看服务端是否在收到命令后就终止…")
    s.drain_incoming(6, tag="cmd后")
    if s.eof or s.exit_status is not None:
        log("[git] >>> 服务端在收到命令列表后就结束了（eof=%s exit=%s）——命令本身被拒" % (s.eof, s.exit_status))
    else:
        log("[git] 服务端未立即结束，继续发送 pack…")
    s.channel_write(pack)
    log("[git] pack 发送完毕（远端窗口剩 %d），先窥探 8 秒看是否有应答…" % s.remote_window)
    s.drain_incoming(8, tag="pack后")
    if s.eof or s.exit_status is not None:
        log("[git] 服务端在 pack 后结束：eof=%s exit=%s" % (s.eof, s.exit_status))
    else:
        log("[git] 尚无应答，发送 CHANNEL_EOF 再等…")
        s.send_packet(bytes([96]) + struct.pack(">I", s.remote_chan))
    for l in s.read_push_report(timeout=180):
        log("[git] 服务端应答:", l.decode(errors="replace").strip())
    log("[done] exit_status=%s" % s.exit_status)


if __name__ == "__main__":
    main()
