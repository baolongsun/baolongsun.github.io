# -*- coding: utf-8 -*-
"""
Auto-publish script for baolongsun.github.io

Usage:
  1. Put article HTML file in ai-infra/
  2. Edit ai-infra/posts.json to add article metadata
  3. Push to GitHub - GitHub Actions runs this script automatically

Auto-updates: homepage, archives, categories, tags, search index, AI Infra page.
"""
import json, os, re

BASE = os.path.dirname(os.path.abspath(__file__))
AI_INFRA = os.path.join(BASE, "ai-infra")
POSTS_JSON = os.path.join(AI_INFRA, "posts.json")
START = "<!-- AUTO-START -->"
END = "<!-- AUTO-END -->"

def load_posts():
    with open(POSTS_JSON, "r", encoding="utf-8") as f:
        posts = json.load(f)
    posts.sort(key=lambda p: p["date"], reverse=True)
    return posts

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def write_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def tag_slug(tag):
    return tag.replace(" ", "-")

def inject_markers(content, anchor_pattern, mode="before"):
    if START in content:
        return content
    m = re.search(anchor_pattern, content)
    if not m:
        print("    WARNING: anchor not found:", anchor_pattern[:50])
        return content
    pos = m.start() if mode == "before" else m.end()
    return content[:pos] + START + "\n" + END + "\n" + content[pos:]

def replace_between(content, new_html):
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if pattern.search(content):
        return pattern.sub(START + "\n" + new_html + "\n" + END, content)
    return content

def update_homepage(posts):
    path = os.path.join(BASE, "index.html")
    content = read_file(path)
    content = inject_markers(content, r'  <div class="row mx-auto index-card">', "before")
    cards = []
    for p in posts:
        tag = p["tags"][0] if p.get("tags") else "AI Infra"
        card = (
            '<div class="row mx-auto index-card">\n'
            '    <article class="col-12 col-md-12 mx-auto index-info">\n'
            '      <h2 class="index-header">\n'
            '        <a href="{url}" target="_self">{title}</a>\n'
            '      </h2>\n'
            '      <a class="index-excerpt index-excerpt__noimg" href="{url}" target="_self">\n'
            '        <div>{excerpt}</div>\n'
            '      </a>\n'
            '      <div class="index-btm post-metas">\n'
            '        <div class="post-meta mr-3">\n'
            '          <i class="iconfont icon-date"></i>\n'
            '          <time datetime="{date}" pubdate>{date_short}</time>\n'
            '        </div>\n'
            '        <div class="post-meta">\n'
            '          <i class="iconfont icon-tags"></i>\n'
            '          <a href="/tags/{slug}/">#{tag}</a>\n'
            '        </div>\n'
            '      </div>\n'
            '    </article>\n'
            '  </div>'
        ).format(url=p["url"], title=p["title"], excerpt=p["excerpt"],
                 date=p["date"], date_short=p["date"][:10],
                 tag=tag, slug=tag_slug(tag))
        cards.append(card)
    content = replace_between(content, "\n\n".join(cards))
    write_file(path, content)
    print("  Homepage updated")

def update_archives(posts):
    path = os.path.join(BASE, "archives", "index.html")
    content = read_file(path)
    content = inject_markers(content, r'<p class="h5">2023</p>', "before")
    by_year = {}
    for p in posts:
        y = p["date"][:4]
        by_year.setdefault(y, []).append(p)
    parts = []
    for y in sorted(by_year.keys(), reverse=True):
        parts.append('<p class="h5">{}</p>'.format(y))
        for p in by_year[y]:
            mmdd = p["date"][5:7] + "-" + p["date"][8:10]
            entry = (
                '<a href="{url}" class="list-group-item list-group-item-action">\n'
                '      <time>{mmdd}</time>\n'
                '      <div class="list-group-item-title">{title}</div>\n'
                '    </a>'
            ).format(url=p["url"], mmdd=mmdd, title=p["title"])
            parts.append(entry)
    content = replace_between(content, "\n\n".join(parts))
    total = content.count('class="list-group-item list-group-item-action"')
    content = re.sub(r'共计 [0-9]+ 篇文章', f'共计 {total} 篇文章', content, count=1)
    write_file(path, content)
    print("  Archives updated")

def update_categories(posts):
    path = os.path.join(BASE, "categories", "index.html")
    content = read_file(path)
    if START not in content:
        content = re.sub(r'(<div class="category-list">)', r'\1\n' + START + "\n" + END, content)
    by_cat = {}
    for p in posts:
        c = p.get("category", "AI Infra")
        by_cat.setdefault(c, []).append(p)
    items = []
    for cat, cps in by_cat.items():
        links = []
        for p in cps:
            link = (
                '<li><a href="{url}">{title}</a>'
                ' <span class="post-date">{date}</span></li>'
            ).format(url=p["url"], title=p["title"], date=p["date"][:10])
            links.append(link)
        item = (
            '<div class="category-item">\n'
            '    <h3><a href="/ai-infra/">{cat}</a>'
            ' <span class="category-count">{n}</span></h3>\n'
            '    <ul class="category-posts">\n{links}\n    </ul>\n'
            '  </div>'
        ).format(cat=cat, n=len(cps), links="\n      ".join(links))
        items.append(item)
    content = replace_between(content, "\n  \n".join(items))
    write_file(path, content)
    print("  Categories updated")

def update_tags_page(posts):
    path = os.path.join(BASE, "tags", "index.html")
    content = read_file(path)
    if START not in content:
        content = re.sub(r'(<div class="text-center tagcloud">)', r'\1\n' + START + "\n" + END, content)
    all_tags = {}
    for p in posts:
        for t in p.get("tags", ["AI Infra"]):
            all_tags.setdefault(t, []).append(p)
    cloud = []
    for tag, cps in sorted(all_tags.items()):
        sz = 21 if len(cps) > 1 else 15
        cl = "#7799bb" if len(cps) > 1 else "#bbe"
        link = (
            '<a href="/tags/{slug}/" style="font-size: {sz}px; color: {cl}">{tag}</a>'
        ).format(slug=tag_slug(tag), sz=sz, cl=cl, tag=tag)
        cloud.append(link)
    content = replace_between(content, " ".join(cloud))
    write_file(path, content)
    print("  Tags page updated")

def update_tag_pages(posts):
    all_tags = {}
    for p in posts:
        for t in p.get("tags", ["AI Infra"]):
            all_tags.setdefault(t, []).append(p)
    template_path = os.path.join(BASE, "tags", "python", "index.html")
    if not os.path.exists(template_path):
        print("  WARNING: no tag template (tags/python/index.html)")
        return
    tpl = read_file(template_path)
    for tag, cps in all_tags.items():
        slug = tag_slug(tag)
        tag_dir = os.path.join(BASE, "tags", slug)
        os.makedirs(tag_dir, exist_ok=True)
        page = tpl
        page = page.replace("/tags/python/", "/tags/{}/".format(slug))
        page = page.replace("#python", "#" + tag)
        page = re.sub(r"<title>.*?</title>", "<title>{} - Baolong</title>".format(tag), page)
        page = re.sub(r'data-typed-text=".*?"', 'data-typed-text="{}"'.format(tag), page)
        page = page.replace('标签 - python', '标签 - ' + tag)
        page = re.sub(r'共计 [0-9]+ 篇文章', f'共计 {len(cps)} 篇文章', page, count=1)
        # The template has one sample post. Generate the whole year list for each tag.
        start = page.index('<p class="h5">', page.index('<div class="list-group">'))
        end = page.index('\n</div>', start)
        new_items = []
        year = None
        for p in cps:
            if p["date"][:4] != year:
                year = p["date"][:4]
                new_items.append(f'<p class="h5">{year}</p>')
            entry = (
                '<a href="{url}" class="list-group-item list-group-item-action">\n'
                '      <time>{date}</time>\n'
                '      <div class="list-group-item-title">{title}</div>\n'
                '    </a>'
            ).format(url=p["url"], date=p["date"][:10], title=p["title"])
            new_items.append(entry)
        page = page[:start] + "\n    ".join(new_items) + page[end:]
        write_file(os.path.join(tag_dir, "index.html"), page)
        print("  Tag page: tags/{}/".format(slug))

def update_search(posts):
    path = os.path.join(BASE, "local-search.xml")
    content = read_file(path)
    content = re.sub(r'<!-- AUTO-SEARCH-START -->.*?<!-- AUTO-SEARCH-END -->\n*', '', content, flags=re.DOTALL)
    entries = []
    for p in posts:
        esc = p["excerpt"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        tags_xml = "\n      ".join("<tag>{}</tag>".format(t) for t in p.get("tags", ["AI Infra"]))
        entry = (
            '<!-- AUTO-SEARCH-START -->\n'
            '  <entry>\n'
            '    <title>{title}</title>\n'
            '    <link href="{url}"/>\n'
            '    <url>{url}</url>\n'
            '    <content type="html"><![CDATA[<p>{excerpt}</p>]]></content>\n'
            '    <tags>\n      {tags}\n    </tags>\n'
            '  </entry>\n'
            '<!-- AUTO-SEARCH-END -->'
        ).format(title=p["title"], url=p["url"], excerpt=esc, tags=tags_xml)
        entries.append(entry)
    insert = "\n\n" + "\n\n".join(entries) + "\n"
    content = content.rstrip().removesuffix("</search>").rstrip() + insert + "</search>\n"
    write_file(path, content)
    print("  Search index updated")

def update_ai_infra_page(posts):
    path = os.path.join(AI_INFRA, "index.html")
    content = read_file(path)
    if START not in content:
        content = re.sub(r'(<ul>)', r'\1\n' + START + "\n" + END, content)
    items = []
    for p in posts:
        href = p["url"]
        if href.startswith("/ai-infra/"):
            href = href.replace("/ai-infra/", "")
        item = (
            '<li>\n'
            '        <a href="{href}" target="_blank"><strong>{title}</strong></a>\n'
            '        <span> &middot; {date}</span>\n'
            '        <p>{excerpt}</p>\n'
            '      </li>'
        ).format(href=href, title=p["title"], date=p["date"][:10], excerpt=p["excerpt"])
        items.append(item)
    content = replace_between(content, "\n      ".join(items))
    write_file(path, content)
    print("  AI Infra page updated")

def main():
    print("Loading posts.json...")
    posts = load_posts()
    print("Found {} post(s)".format(len(posts)))
    print("Updating site files:")
    update_homepage(posts)
    update_archives(posts)
    update_categories(posts)
    update_tags_page(posts)
    update_tag_pages(posts)
    update_search(posts)
    update_ai_infra_page(posts)
    print("\nDone!")

if __name__ == "__main__":
    main()
