# -*- coding: utf-8 -*-
"""实验八 步骤2：为官方 DeepDiver 的两个留空接口提供**免费**实现。

官方 deepdiver_v2/src/tools/mcp_tools.py 里：
  * `_generic_search`       —— 只有 NotImplementedError 占位，注释说明「请自行实现」
  * `_content_extractor`    —— 默认走 JINA（付费）

官方 README 建议 Serper + JINA，但两者都需要付费额度。本脚本不改官方源码，
在运行时用猴子补丁替换这两个方法，改用：
  * 搜索：Bing（cn.bing.com）网页结果解析，无需密钥
  * 抓取：直接 HTTP GET + BeautifulSoup 正文抽取，无需密钥

**这是与原配置的偏离，必须在报告中如实写明。** 免费通道的结果质量、
反爬限制、时效性都与 Serper/JINA 不同，因此复现出的准确率不能直接与
官方的 BrowseComp-zh=18 对比。

用法（在官方仓库 deepdiver_v2 目录下）：
    import sys; sys.path.insert(0, '<本文件所在目录>')
    from 免费搜索抓取适配_20261103 import install_adapters
    install_adapters()
"""
import os
import random
import re
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List

UA_POOL = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 Edg/122.0.0.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 '
    '(KHTML, like Gecko) Version/17.4 Safari/605.1.15',
]

# 统计信息，便于报告里说明「实际调用了多少次外部请求」
STATS = {'搜索请求': 0, '搜索失败': 0, '抓取请求': 0, '抓取失败': 0,
         '搜索字节': 0, '抓取字节': 0}


def _headers(extra=None):
    h = {
        'User-Agent': random.choice(UA_POOL),
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        'Connection': 'close',
    }
    if extra:
        h.update(extra)
    return h


def _get(url, timeout=20, retries=3, referer=None):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=_headers(
                {'Referer': referer} if referer else None))
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise last


# ---------------------------------------------------------------- 搜索
def sogou_search(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
    """用搜狗网页搜索（中文效果明显好于 Bing），返回 [{title, link, snippet, date}]。

    搜狗的结果链接是 /link?url=... 的跳转，但结果节点上带有 data-url 属性，
    直接取它即可拿到真实地址，不必再发一次请求。
    """
    from bs4 import BeautifulSoup

    url = 'https://www.sogou.com/web?query=' + urllib.parse.quote(query, safe='')
    STATS['搜索请求'] += 1
    try:
        raw = _get(url)
    except Exception:
        STATS['搜索失败'] += 1
        raise
    STATS['搜索字节'] += len(raw)

    soup = BeautifulSoup(raw.decode('utf-8', 'ignore'), 'html.parser')
    out, seen = [], set()
    for box in soup.select('div.vrwrap'):
        h3 = box.find('h3')
        a = h3.find('a') if h3 else None
        if not a:
            continue
        title = a.get_text(' ', strip=True)
        link = ''
        holder = box.find(attrs={'data-url': True})
        if holder:
            link = holder['data-url']
        if not link:
            href = a.get('href') or ''
            link = href if href.startswith('http') else 'https://www.sogou.com' + href
        if not link.startswith('http') or link in seen:
            continue
        seen.add(link)

        text = box.get_text(' ', strip=True)
        snippet = text.replace(title, '', 1).strip()
        snippet = re.sub(r'推荐您搜索\s*$', '', snippet).strip()
        if len(snippet) > 600:
            snippet = snippet[:600]

        date = 'unknown'
        m = re.search(r'(20\d{2}-\d{1,2}-\d{1,2}|\d+\s*(?:小时|分钟|天)前)', text)
        if m:
            date = m.group(1)

        out.append({'title': title, 'link': link, 'snippet': snippet, 'date': date})
        if len(out) >= max_results:
            break
    return out


def bing_search(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
    """用 Bing 网页版搜索。实测中文多词查询会退化成单字匹配，仅作为搜狗失败时的兜底。"""
    from bs4 import BeautifulSoup

    # 用 %20 而不是 '+' 编码空格：实测 Bing 对 '+' 编码的中文查询会退化成单字匹配
    url = ('https://cn.bing.com/search?q=' + urllib.parse.quote(query, safe='')
           + '&count=' + str(min(max_results, 15)))
    STATS['搜索请求'] += 1
    try:
        raw = _get(url)
    except Exception:
        STATS['搜索失败'] += 1
        raise
    STATS['搜索字节'] += len(raw)

    soup = BeautifulSoup(raw.decode('utf-8', 'ignore'), 'html.parser')
    out = []
    seen = set()
    for li in soup.select('li.b_algo'):
        a = li.find('a', href=True)
        if not a:
            continue
        link = a['href']
        if not link.startswith('http') or link in seen:
            continue
        seen.add(link)
        title = a.get_text(' ', strip=True)
        snippet = ''
        p = li.find('p') or li.find('div', class_=re.compile('b_caption|b_snippet'))
        if p:
            snippet = p.get_text(' ', strip=True)
        date = ''
        d = li.find('span', class_=re.compile('news_dt|b_algoSlug'))
        if d:
            date = d.get_text(' ', strip=True)
        out.append({'title': title, 'link': link, 'snippet': snippet,
                    'date': date or 'unknown'})
        if len(out) >= max_results:
            break
    return out


def search(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
    """搜狗为主、Bing 兜底。"""
    try:
        rows = sogou_search(query, max_results)
        if rows:
            STATS['搜索成功通道'] = STATS.get('搜索成功通道', {})
            STATS['搜索通道_搜狗'] = STATS.get('搜索通道_搜狗', 0) + 1
            return rows
    except Exception:
        pass
    STATS['搜索通道_Bing兜底'] = STATS.get('搜索通道_Bing兜底', 0) + 1
    return bing_search(query, max_results)


# ---------------------------------------------------------------- 抓取
BLOCK_TAGS = ['script', 'style', 'nav', 'footer', 'header', 'aside', 'form',
              'noscript', 'iframe', 'svg']


def fetch_text(url: str, max_tokens: int = 100000) -> str:
    """直接抓网页并抽正文。max_tokens 按「约 1 token = 1.5 字符」粗估截断。"""
    from bs4 import BeautifulSoup

    if urllib.parse.urlparse(url).scheme not in ('http', 'https'):
        raise ValueError('仅接受 http/https 地址')
    STATS['抓取请求'] += 1
    try:
        raw = _get(url, timeout=25, referer='https://www.sogou.com/')
    except Exception:
        STATS['抓取失败'] += 1
        raise
    STATS['抓取字节'] += len(raw)

    # 编码：优先声明，其次 utf-8，最后 gb18030（中文站常见）
    html = None
    for enc in ('utf-8', 'gb18030'):
        try:
            html = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if html is None:
        html = raw.decode('utf-8', 'ignore')

    soup = BeautifulSoup(html, 'html.parser')
    title = soup.title.get_text(strip=True) if soup.title else ''

    # 先取 meta 描述做兜底：不少中文站（头条、微信公众号）正文靠 JS 渲染，
    # 直接取 body 文本会得到 0 字，这时至少把摘要交回去。
    meta_desc = ''
    for sel in ('meta[name="description"]', 'meta[property="og:description"]'):
        tag = soup.select_one(sel)
        if tag and tag.get('content'):
            meta_desc = tag['content'].strip()
            break

    for t in soup(BLOCK_TAGS):
        t.decompose()
    text = soup.get_text('\n', strip=True)
    text = re.sub(r'\n{2,}', '\n', text)

    if len(text) < 200 and meta_desc:
        text = (text + '\n【页面摘要】' + meta_desc).strip()

    if not text.strip():
        text = ('【正文为空：该页面可能依赖 JavaScript 渲染，'
                '或拒绝了无浏览器的抓取。搜索引擎摘要见上方结果列表。】')

    limit = int(max_tokens * 1.5)
    if len(text) > limit:
        text = text[:limit] + '\n……（已按 token 预算截断）'
    return f'# {title}\n\n{text}' if title else text


# ---------------------------------------------------------------- 安装补丁
def install_adapters(verbose: bool = True):
    """把免费实现装到官方 MCPTools 上。返回统计字典。"""
    from src.tools.mcp_tools import MCPTools, MCPToolResult

    if getattr(MCPTools, '_free_adapters_installed', False):
        if verbose:
            print('免费适配器已安装过，跳过')
        return STATS

    def _generic_search(self, query: str, max_results: int, config: Dict[str, Any]):
        try:
            rows = search(query, max_results)
            if not rows:
                return MCPToolResult(success=False, error='Bing 返回 0 条结果')
            return MCPToolResult(success=True, data={'organic': rows})
        except Exception as e:
            return MCPToolResult(success=False,
                                 error=f'{type(e).__name__}: 免费搜索未完成 ({e})')

    def _content_extractor(self, url: str, max_tokens: int, config: Dict[str, Any]):
        try:
            return MCPToolResult(success=True, data=fetch_text(url, max_tokens))
        except Exception as e:
            return MCPToolResult(success=False,
                                 error=f'{type(e).__name__}: 免费抓取未完成 ({e})')

    MCPTools._generic_search = _generic_search
    MCPTools._content_extractor = _content_extractor
    MCPTools._free_adapters_installed = True

    # 官方代码会读这两个环境变量判断「是否已配置」；给占位符避免被提前拒绝，
    # 真正的实现走上面的补丁。
    os.environ.setdefault('SEARCH_ENGINE_BASE_URL', 'free://bing')
    os.environ.setdefault('SEARCH_ENGINE_API_KEYS', 'free-no-key')
    os.environ.setdefault('URL_CRAWLER_BASE_URL', 'free://direct')
    os.environ.setdefault('URL_CRAWLER_API_KEYS', 'free-no-key')

    if verbose:
        print('已安装免费搜索/抓取适配器（Bing + 直接抓取），未使用 Serper/JINA')
    return STATS


if __name__ == '__main__':
    import json
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    q = sys.argv[1] if len(sys.argv) > 1 else '昇腾 910B 是什么'
    rows = search(q, 5)
    print(f'搜索「{q}」得到 {len(rows)} 条：')
    for r in rows[:5]:
        print('  -', r['title'][:50], '|', r['link'][:70])
    if rows:
        txt = fetch_text(rows[0]['link'], 3000)
        print(f'\n抓取首条正文 {len(txt)} 字：')
        print(txt[:300])
    print('\n统计:', json.dumps(STATS, ensure_ascii=False))
