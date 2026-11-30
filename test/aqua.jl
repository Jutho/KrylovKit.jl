using Aqua
Aqua.test_all(KrylovKit; ambiguities = false)
# treat ambiguities special because of ambiguities between ChainRulesCore and Base
Aqua.test_ambiguities([KrylovKit, Base, Core]; exclude = [Base.:(==)])
