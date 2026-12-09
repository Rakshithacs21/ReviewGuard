document.addEventListener(
    "DOMContentLoaded",
    function () {


        /* =================================================
           CHARACTER COUNTER
        ================================================= */

        const reviewText =
            document.getElementById("reviewText");

        const charCount =
            document.getElementById("charCount");


        if (reviewText && charCount) {

            function updateCharacterCount() {

                charCount.textContent =
                    reviewText.value.length;

            }


            reviewText.addEventListener(
                "input",
                updateCharacterCount
            );


            updateCharacterCount();

        }


        /* =================================================
           PROGRESS BARS
        ================================================= */

        document
            .querySelectorAll("[data-width]")
            .forEach(function (element) {

                const value =
                    Number(element.dataset.width) || 0;


                element.style.width =
                    Math.min(
                        Math.max(value, 0),
                        100
                    ) + "%";

            });


        /* =================================================
           GRAPH BARS
        ================================================= */

        document
            .querySelectorAll("[data-height]")
            .forEach(function (element) {

                const value =
                    Number(element.dataset.height) || 0;


                element.style.height =
                    Math.min(
                        Math.max(value, 0),
                        100
                    ) + "%";

            });


        /* =================================================
           CARD ANIMATION
        ================================================= */

        const cards =
            document.querySelectorAll(
                ".stat-card, " +
                ".dashboard-card, " +
                ".product-modern-card"
            );


        cards.forEach(
            function (card, index) {

                card.style.opacity = "0";

                card.style.transform =
                    "translateY(8px)";


                setTimeout(
                    function () {

                        card.style.transition =
                            "opacity .4s ease, " +
                            "transform .4s ease";

                        card.style.opacity = "1";

                        card.style.transform =
                            "translateY(0)";

                    },
                    index * 60
                );

            }
        );

    }
);