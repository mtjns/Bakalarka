# build with: latexmk   (run inside this folder)
$pdf_mode = 1;
$out_dir  = 'build';
$pdflatex = 'pdflatex -shell-escape -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
@default_files = ('main.tex');
