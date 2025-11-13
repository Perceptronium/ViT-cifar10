I wasn't sure how [Vision Transformers](https://arxiv.org/pdf/2010.11929) worked, so I built a small one from scratch and trained it on Cifar-10 as a toy project. I understand them better now (turns out they work pretty much the same way as regular Transformers, the main difference is in how the input image patch embeddings are handled). Feel free to use this code if it can be useful.

N.B.: This is just a POC implem, I only spent around 2h on this end-to-end, so there is still a bunch that could be improved.


<p align="center">
      <td align="center"><img src="./sanity_check.jpg" width="550"/></td>
</p>
