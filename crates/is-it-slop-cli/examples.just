# CLI example recipes covering all four verdicts, agent mode, and output formats.
# Run from repo root as `just cli::examples::<recipe>`.
# Pretty output even when an agent runs them; the `agent` recipe asks for agent output with --agent.

export IS_IT_SLOP_AGENT := "0"

default:
    @just --justfile {{ source_file() }} --list

# Clear human-written prose (Human verdict)
[no-cd]
human:
    cargo run-cli -- "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal. Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure. We are met on a great battle-field of that war. We have come to dedicate a portion of that field, as a final resting place for those who here gave their lives that that nation might live. It is altogether fitting and proper that we should do this. But, in a larger sense, we can not dedicate, we can not consecrate, we can not hallow this ground."

# Clear AI-generated prose (AI verdict)
[no-cd]
ai:
    cargo run-cli -- "In today's rapidly evolving digital landscape, the intersection of artificial intelligence and modern education represents a transformative paradigm shift that offers unprecedented opportunities for personalized learning. By leveraging sophisticated algorithms and data-driven insights, educators can tailor instructional materials to meet the diverse needs of individual students, thereby fostering deeper engagement and cultivating essential critical-thinking skills. Furthermore, these innovative tools empower teachers to streamline administrative workflows, allowing them to dedicate more meaningful time to mentorship and holistic student development. Ultimately, embracing these technological advancements with thoughtful ethical frameworks will pave the way for a more equitable, dynamic, and future-ready educational ecosystem."

# Human + AI spliced passage (Mixed verdict with spans)
[no-cd]
mixed:
    cargo run-cli -- --spans "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal. Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure. We are met on a great battle-field of that war. We have come to dedicate a portion of that field, as a final resting place for those who here gave their lives that that nation might live. It is altogether fitting and proper that we should do this. But, in a larger sense, we can not dedicate, we can not consecrate, we can not hallow this ground. The brave men, living and dead, who struggled here, have consecrated it, far above our poor power to add or detract. The world will little note, nor long remember what we say here, but it can never forget what they did here. It is for us the living, rather, to be dedicated here to the unfinished work which they who fought here have thus far so nobly advanced. In today's rapidly evolving digital landscape, the intersection of artificial intelligence and modern education represents a transformative paradigm shift that offers unprecedented opportunities for personalized learning. By leveraging sophisticated algorithms and data-driven insights, educators can tailor instructional materials to meet the diverse needs of individual students, thereby fostering deeper engagement and cultivating essential critical-thinking skills. Furthermore, these innovative tools empower teachers to streamline administrative workflows, allowing them to dedicate more meaningful time to mentorship and holistic student development. Ultimately, embracing these technological advancements with thoughtful ethical frameworks will pave the way for a more equitable, dynamic, and future-ready educational ecosystem."

# AI-polished human passage (Mixed verdict with AI-assisted spans)
[no-cd]
ai-assisted:
    printf '%s\n%s\n%s\n' \
        "About Bento BeatBox TV" \
        "On May 14th, JrockRevolution.com and Anime Network launched Bento BeatBox, which became available On Demand across the United States. For viewers who couldn't catch it on television, a ten-minute onsite preview was also offered. Hosted by Xion of VAEIDOS, the premiere showcased five artists, both longtime favorites and rising talents: Gackt, VAMPS, LUNA SEA, Angelo, and DELUHI. The episode also featured a convention segment and a live news update, courtesy of Ai Aota. While strong interest was anticipated, the response exceeded expectations: Bento BeatBox drew over 40,000 views and claimed the #6 spot in Anime Network's rankings." \
        "The next episode airs July 15th, once again hosted by Xion. This time, viewers can expect some familiar faces, along with fan-requested videos. Curious how long until the next show? Head over to JrockRevolution.com and check the countdown clock, which will be restarting soon!" \
        | cargo run-cli -- --spans

# Short ambiguous text (Uncertain verdict + short-text warning)
[no-cd]
uncertain:
    cargo run-cli -- "See you at 3pm by the station."

# Human prose whose word choice reads AI while its structure reads human (Uncertain, branch split)
[no-cd]
split-word-choice:
    cargo run-cli -- "I live my life based on this truth and firmly believe that there would be less gender issues and insecurities in children if they were raised knowing that they do not belong to themselves, but they belong to the Lord. Overall, reading articles such as this one encourage me to one day raise my children knowing that they have a Heavenly Father who loves them and cherishes them deeply and that having their identity firmly rooted in who He is will give them the satisfaction and acceptance that the world can never provide for them. My prayer for the world and specifically for American society and youth is that they would not believe the lies being spread from Satan that make them believe they are better off as another gender than what God made them. I pray that they feel God’s love and acceptance as who He originally created them to be."

# Long borderline human essay showing branch disagreement and raw-vs-sentence signals, with every explanation
[no-cd]
is-the-essay-slop:
    cargo run-cli -- "This article was very thought provoking and caused me to thoroughly evaluate the idea of gender and the role it plays in our society. The article discussed peers using teasing as a way to enforce gender norms. I do not necessarily see this as a problem. God made male and female and made us differently from each other on purpose and for a purpose. God is very intentional with what He makes, and I believe trying to change that would only do more harm. Gender roles and tendencies should not be considered “stereotypes”. Women naturally want to do womanly things because God created us with those womanly desires in our hearts. The same goes for men. God created men in the image of His courage and strength, and He created women in the image of His beauty. He intentionally created women differently than men and we should live our lives with that in mind. It is frustrating to me when I read articles like this and discussion posts from my classmates of so many people trying to conform to the same mundane opinion, so they do not step on people’s toes. I think that is a cowardly and insincere way to live. It is important to use the freedom of speech we have been given in this country, and I personally believe that eliminating gender in our society would be detrimental, as it pulls us farther from God’s original plan for humans. It is perfectly normal for kids to follow gender “stereotypes” because that is how God made us. The reason so many girls want to feel womanly and care for others in a motherly way is not because they feel pressured to fit into social norms. It is because God created and chose them to reflect His beauty and His compassion in that way. In Genesis, God says that it is not good for man to be alone, so He created a helper for man (which is a woman). Many people assume the word “helper” in this context to be condescending and offensive to women. However, the original word in Hebrew is “ezer kenegdo” and that directly translates to “helper equal to”. Additionally, God describes Himself in the Bible using “ezer kenegdo”, or “helper”, and He describes His Holy Spirit as our Helper as well. This shows the importance God places on the role of the helper (women’s roles). God does not view women as less significant than men. He created us with such intentionally and care and He made women in his image of being a helper, and in the image of His beauty. If leaning into that role means I am “following gender stereotypes” then I am happy to be following a stereotype that aligns with the gifts and abilities God gave me as a woman. I do not think men and women are pressured to be more masculine or feminine. I strongly disagree with the idea from the article that encouraging acceptance of diverse gender expressions could improve students’ confidence. Society pushing the lie that there are multiple genders and everyone should be whatever they want to be is demonic and severely harms American youth. I do not want kids to be teased or bullied in school. However, pushing the lie that everyone has their own truth and everyone can do whatever they want and be whoever they want is not biblical whatsoever. The Bible says that our lives are not our own but that our lives and bodies belong to the Lord for His glory. I live my life based on this truth and firmly believe that there would be less gender issues and insecurities in children if they were raised knowing that they do not belong to themselves, but they belong to the Lord. Overall, reading articles such as this one encourage me to one day raise my children knowing that they have a Heavenly Father who loves them and cherishes them deeply and that having their identity firmly rooted in who He is will give them the satisfaction and acceptance that the world can never provide for them. My prayer for the world and specifically for American society and youth is that they would not believe the lies being spread from Satan that make them believe they are better off as another gender than what God made them. I pray that they feel God’s love and acceptance as who He originally created them to be." --verbose --spans --chunks

# Structured ANSI-free agent-mode output on the essay example
[no-cd]
agent:
    cargo run-cli -- --agent "This article was very thought provoking and caused me to thoroughly evaluate the idea of gender and the role it plays in our society. The article discussed peers using teasing as a way to enforce gender norms. I do not necessarily see this as a problem. God made male and female and made us differently from each other on purpose and for a purpose. God is very intentional with what He makes, and I believe trying to change that would only do more harm. Gender roles and tendencies should not be considered “stereotypes”. Women naturally want to do womanly things because God created us with those womanly desires in our hearts. The same goes for men. God created men in the image of His courage and strength, and He created women in the image of His beauty. He intentionally created women differently than men and we should live our lives with that in mind."

# Several documents, one per line: one compact row each, then a summary (pretty, then agent)
[no-cd]
batch:
    printf '%s\n' \
        "See you at 3pm by the station." \
        "In today's rapidly evolving digital landscape, the intersection of artificial intelligence and modern education represents a transformative paradigm shift that offers unprecedented opportunities for personalized learning. By leveraging sophisticated algorithms and data-driven insights, educators can tailor instructional materials to meet the diverse needs of individual students." \
        "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal. Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure." \
        | cargo run-cli -- -i lines
    printf '%s\n' "See you at 3pm by the station." "Four score and seven years ago our fathers brought forth on this continent, a new nation." \
        | cargo run-cli -- --agent -i lines

# A binary threshold in place of the calibrated bands, on the AI-assisted passage
[no-cd]
threshold:
    printf '%s\n' \
        "On May 14th, JrockRevolution.com and Anime Network launched Bento BeatBox, which became available On Demand across the United States. For viewers who couldn't catch it on television, a ten-minute onsite preview was also offered. Hosted by Xion of VAEIDOS, the premiere showcased five artists, both longtime favorites and rising talents: Gackt, VAMPS, LUNA SEA, Angelo, and DELUHI. The episode also featured a convention segment and a live news update, courtesy of Ai Aota. While strong interest was anticipated, the response exceeded expectations: Bento BeatBox drew over 40,000 views and claimed the #6 spot in Anime Network's rankings." \
        | cargo run-cli -- --threshold 0.5

# Machine-readable output formats
[no-cd]
formats:
    @echo "=== Output formats ==="
    cargo run-cli -- -o label "This is a test text."
    cargo run-cli -- -o score "This is a test text."
    cargo run-cli -- -o binary "This is a test text."
    cargo run-cli -- -o tsv "This is a test text."
    cargo run-cli -- -o json "This is a test text."
    cargo run-cli -- -o jsonl "This is a test text."

# Run all verdict examples in sequence
[no-cd]
all: human ai mixed ai-assisted uncertain split-word-choice batch threshold
