window.onload = function(){

    setTimeout(function(){

        document.getElementById("splash").style.display = "none";

    }, 1200);

};

function showLoader(){

    document.getElementById("splash").style.display = "flex";
}