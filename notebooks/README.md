# Notebooks

Sur le cluster, seul le noyau du notebook voit le GPU : les scripts y sont lancés avec `%run`,
ce qui garde les passages et l'index FAISS (~50 Go) en mémoire d'un run à l'autre.
`cellules_notebook.md` contient les cellules utilisées pour les Tables 2 et 6.
