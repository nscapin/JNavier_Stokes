# # Source files as pages
#
# Every file is a literate document: top-level lines starting with `# ` are markdown, with
# equations as `$...$` and `$$...$$`; everything else is code, and a top-level `## ` stays a code
# comment. This script renders files to HTML in a temporary folder and opens them in the browser,
# so nothing is written to the repository. Equations are typeset by KaTeX, loaded from the web.
#
#     julia bin/show.jl src/poisson.jl        # one page
#     julia bin/show.jl src cases             # an index of all the .jl files in these folders
#     julia bin/show.jl --md pages src cases  # markdown pages into pages/, for GitHub (see below)

using Markdown

# Split a file into markdown and fenced code.
function literate(file)
    out, code = IOBuffer(), String[]
    function flush()
        any(!isempty ∘ strip, code) && print(out, "\n```julia\n", strip(join(code, "\n"), '\n'), "\n```\n\n")
        empty!(code)
    end
    for l in eachline(file)
        if l == "#" || startswith(l, "# ")
            flush()
            println(out, chop(l; head = min(2, length(l)), tail = 0))
        else
            push!(code, startswith(l, "## ") ? l[2:end] : l)
        end
    end
    flush()
    String(take!(out))
end

# The markdown parser does not know about TeX: equations are set aside, outside code, and put back
# into the HTML for KaTeX.
function tohtml(md)
    math = String[]
    keep(s) = s[1] == '`' ? s : (push!(math, s); "MATHTOKEN$(length(math))X")
    parts = split(md, "```")
    for i in 1:2:length(parts)
        parts[i] = replace(parts[i], r"`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$"s => keep)
    end
    html = Markdown.html(Markdown.parse(join(parts, "```")))
    esc(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
    replace(html, r"MATHTOKEN(\d+)X" => t -> esc(math[parse(Int, t[10:end-1])]))
end

const KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
page(title, body) = """
    <!doctype html><meta charset="utf-8"><title>$title</title>
    <link rel="stylesheet" href="$KATEX/katex.min.css">
    <script defer src="$KATEX/katex.min.js"></script>
    <script defer src="$KATEX/contrib/auto-render.min.js" onload="renderMathInElement(document.body,
      {delimiters: [{left: '\$\$', right: '\$\$', display: true}, {left: '\$', right: '\$', display: false}]})"></script>
    <style>
      body {max-width: 54em; margin: 2em auto; padding: 0 1em; font: 16px/1.5 sans-serif}
      pre {background: #f5f5f5; padding: .7em; overflow-x: auto} code {font-size: 88%}
      table {border-collapse: collapse} td, th {border: 1px solid #ccc; padding: .2em .6em}
    </style>
    $body
    """

# `--md dir` writes the pages as markdown files into `dir`, with the same folder structure and a
# README.md that lists them, and opens nothing. GitHub displays them, equations included: the
# workflow `.github/workflows/docs.yml` runs this on every push and puts the result on the branch
# `docs`, so the sources can be read as pages on github.com while `main` holds only the code.
args = copy(ARGS)
i = findfirst(==("--md"), args)
md = i === nothing ? nothing : (o = args[i+1]; deleteat!(args, i:i+1); o)

files = String[]
for a in args
    isdir(a) ? append!(files, sort(filter(endswith(".jl"), [joinpath(r, f) for (r, _, fs) in walkdir(a) for f in fs]))) :
               push!(files, a)
end
isempty(files) && (println("usage: julia bin/show.jl [--md dir] file.jl|folder ..."); exit(1))

if md !== nothing
    page_md(f) = replace(f, r"^\./" => "", r"\.jl$" => ".md")
    for f in files
        p = joinpath(md, page_md(f))
        mkpath(dirname(p))
        repo = get(ENV, "GITHUB_REPOSITORY", "nscapin/JNavier_Stokes")
        write(p, literate(f), "\n---\nSource: [`$f`](https://github.com/$repo/blob/main/$f)\n")
    end
    list = join(("- [`$f`]($(page_md(f)))" for f in files), "\n")
    write(joinpath(md, "README.md"), "# JNavierStokes: the sources as pages\n\n" *
          "Generated from the branch `main` on every push; the code is in the `.jl` files there.\n\n$list\n")
    exit()
end

dir = mktempdir(; cleanup = false)
name(f) = replace(f, r"^\./" => "", "/" => "_") * ".html"
for f in files
    write(joinpath(dir, name(f)), page(f, tohtml(literate(f))))
end
first_page = if length(files) == 1
    joinpath(dir, name(files[1]))
else
    readme = isfile("README.md") ? tohtml(read("README.md", String)) : ""
    list = join(("<li><a href=\"$(name(f))\">$f</a></li>" for f in files), "\n")
    write(joinpath(dir, "index.html"), page("JNavierStokes", readme * "<h2>Source files</h2>\n<ul>\n$list\n</ul>"))
    joinpath(dir, "index.html")
end
println(first_page)
run(`$(Sys.isapple() ? "open" : "xdg-open") $first_page`; wait = false)
